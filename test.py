import os
import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.meter import Meter
from common.utils import compute_accuracy, load_model, setup_run, by
from models.dataloader.samplers import CategoriesSampler
from models.dataloader.data_utils import dataset_builder
from models.msfin import MSFIN


# ---------------------------------------------------------------------------
# Helper: reshape selected-local features after MSFN tokenisation
# ---------------------------------------------------------------------------

def local_shape(sele_local_shot, sele_local_query, args):
    """
    Merge the patch dimension back into the token dimension so that
    downstream mfin sees a single long sequence of tokens per image.

    Input:  sele_local_shot  [way * n_patch, C, num_token]
            sele_local_query [way*query * n_patch, C, num_token]

    Output: sele_local_shot  [way,        C, n_patch * num_token]
            sele_local_query [way*query,  C, n_patch * num_token]
    """
    _, c, n = sele_local_shot.shape

    sele_local_shot = sele_local_shot.reshape(args.way, -1, c, n)
    sele_local_shot = sele_local_shot.permute(0, 2, 1, 3).reshape(args.way, c, -1)

    sele_local_query = sele_local_query.reshape(args.way * args.query, -1, c, n)
    sele_local_query = sele_local_query.permute(0, 2, 1, 3).reshape(
        args.way * args.query, c, -1)

    return sele_local_shot, sele_local_query


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluate(epoch, model, loader, args=None, set='val'):
    """
    Run one pass over *loader* in eval mode and return
    (avg_loss, avg_acc, 95%_confidence_interval).

    The pipeline mirrors train() in train.py exactly:
      encoder → local_feat1/2 → msfn1/2 → concat → mfin
    """
    model.eval()

    loss_meter = Meter()
    acc_meter  = Meter()

    label = torch.arange(args.way).repeat(args.query).cuda()
    k     = args.way * args.shot

    tqdm_gen = tqdm.tqdm(loader)

    with torch.no_grad():
        for i, (data, _) in enumerate(tqdm_gen, 1):
            data = data.cuda()

            # ---- Step 1: extract two-scale features ----
            model.module.mode = 'encoder'
            data1, data2 = model(data)           # [B,320,10,10], [B,640,5,5]

            # ---- Step 2: split support / query ----
            data_shot1,  data_query1  = data1[:k], data1[k:]
            data_shot2,  data_query2  = data2[:k], data2[k:]

            # Prototype averaging for k-shot (k > 1)
            if args.shot > 1:
                data_shot1 = data_shot1.view(
                    args.shot, args.way, *data_shot1.shape[1:]).mean(dim=0)
                data_shot2 = data_shot2.view(
                    args.shot, args.way, *data_shot2.shape[1:]).mean(dim=0)

            # ---- Step 3: local patch features (scale 1) ----
            model.module.mode = 'local_feat1'
            local_shot1  = model(data_shot1)
            local_query1 = model(data_query1)

            # ---- Step 4: local patch features (scale 2) ----
            model.module.mode = 'local_feat2'
            local_shot2  = model(data_shot2)
            local_query2 = model(data_query2)

            # ---- Step 5: msfn1 – global tokens + selected local tokens ----
            model.module.mode = 'msfn1'
            glo_shot1         = model(data_shot1)
            glo_query1        = model(data_query1)
            sele_local_shot1  = model(local_shot1)
            sele_local_query1 = model(local_query1)
            sele_local_shot1, sele_local_query1 = local_shape(
                sele_local_shot1, sele_local_query1, args)

            # ---- Step 6: msfn2 – global tokens + selected local tokens ----
            model.module.mode = 'msfn2'
            glo_shot2         = model(data_shot2)
            glo_query2        = model(data_query2)
            sele_local_shot2  = model(local_shot2)
            sele_local_query2 = model(local_query2)
            sele_local_shot2, sele_local_query2 = local_shape(
                sele_local_shot2, sele_local_query2, args)

            # ---- Step 7: concatenate all tokens ----
            all_shot = torch.cat(
                (glo_shot1, glo_shot2, sele_local_shot1, sele_local_shot2), dim=-1)
            all_qry  = torch.cat(
                (glo_query1, glo_query2, sele_local_query1, sele_local_query2), dim=-1)

            # ---- Step 8: mfin similarity (eval mode → single logit tensor) ----
            model.module.mode = 'mfin'
            logits = model((all_shot, all_qry))

            loss = F.cross_entropy(logits, label)
            acc  = compute_accuracy(logits, label)

            loss_meter.update(loss.item())
            acc_meter.update(acc)
            tqdm_gen.set_description(
                f'[{set:^5}] epo:{epoch:>3} | '
                f'avg.loss:{loss_meter.avg():.4f} | '
                f'avg.acc:{by(acc_meter.avg())} (curr:{acc:.3f})')

    return loss_meter.avg(), acc_meter.avg(), acc_meter.confidence_interval()


# ---------------------------------------------------------------------------
# Test entry point
# ---------------------------------------------------------------------------

def test_main(model, args):
    """Load the best checkpoint and evaluate on the test split."""
    model = load_model(model, os.path.join(args.save_path, 'max_acc.pth'))

    Dataset   = dataset_builder(args)
    test_set  = Dataset('test', args)
    sampler   = CategoriesSampler(
        test_set.label, args.test_episode, args.way, args.shot + args.query)
    test_loader = DataLoader(
        test_set, batch_sampler=sampler, num_workers=8, pin_memory=True)

    _, test_acc, test_ci = evaluate('best', model, test_loader, args, set='test')
    print(f'[final] epo:{"best":>3} | {by(test_acc)} +- {test_ci:.3f}')

    return test_acc, test_ci


# ---------------------------------------------------------------------------
# Stand-alone test script
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    args = setup_run(arg_mode='test')

    model = MSFIN(args).cuda()
    model = nn.DataParallel(model, device_ids=args.device_ids)

    test_main(model, args)
