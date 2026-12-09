import torch
import torch.nn.functional as F


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    result_batch = {}

    result_batch["audio_length"] = torch.tensor(
        [elem["audio"].shape[-1] for elem in dataset_items]
    )

    mx = max(elem["audio"].shape[-1] for elem in dataset_items)

    for elem in dataset_items:
        elem["audio"] = F.pad(elem["audio"], (0, mx - elem["audio"].shape[-1]))

    result_batch["audio"] = torch.stack([elem["audio"] for elem in dataset_items])

    result_batch["path"] = [elem["path"] for elem in dataset_items]
    result_batch["text"] = [elem["text"] for elem in dataset_items]

    return result_batch
