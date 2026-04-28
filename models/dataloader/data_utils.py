def dataset_builder(args):
    """Return the dataset class corresponding to args.dataset."""
    name = args.dataset.lower()

    if name == 'cub':
        from models.dataloader.cub import CUBDataset
        return CUBDataset

    elif name == 'mini':
        from models.dataloader.mini_imagenet import MiniImageNet
        return MiniImageNet

    elif name == 'tiered':
        from models.dataloader.tiered_imagenet import TieredImageNet
        return TieredImageNet

    elif name == 'fc100':
        from models.dataloader.fc100 import FC100
        return FC100

    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')
