import random
import torch

# Generate class selections for successive batches.
class LabelSampler(object):
    def __init__(self, batch_num, class_num, select_class_num):
        self.class_num = class_num
        self.select_class_num = select_class_num
        self.set_batch_num(batch_num)

    def set_batch_num(self, batch_num):
        self.labels = []
        while len(self.labels) < batch_num:
            labels = random.sample(list(range(self.class_num)), self.select_class_num)
            self.labels.append(labels)

    def __getitem__(self, index):
        return self.labels[index]

    def __iter__(self):
        return iter(self.labels)

    def __len__(self):
        return len(self.labels)

# Construct batches using the selected classes.
class BatchSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, label_sampler, batch_size):
        self.dataset = dataset
        self.label_sampler = label_sampler
        if batch_size % label_sampler.select_class_num != 0:
            raise ValueError('batch_size setting error')
        self.batch_size = batch_size
        self.per_num = batch_size // label_sampler.select_class_num

    def __iter__(self):
        indexes = []
        is_unlabeled = self.dataset.type == 'unlabeled'

        if is_unlabeled:
            if not self.dataset.pseudo_labels:
                raise ValueError('pseudo_labels computed error')
            valid_indices = self.dataset.get_valid_indices()
            if not valid_indices:
                return

        for labels in self.label_sampler:
            idxs = self.dataset.get_indexes_by_labels(labels, self.per_num)

            if is_unlabeled:
                min_size = min(self.batch_size, max(2, self.batch_size // 2))
                if len(idxs) < min_size:
                    additional_needed = min_size - len(idxs)
                    selected = set(idxs)
                    available = [idx for idx in valid_indices if idx not in selected]
                    idxs.extend(random.sample(
                        available, min(additional_needed, len(available))
                    ))

                    if len(idxs) < min_size:
                        idxs.extend(random.choices(
                            valid_indices, k=min_size - len(idxs)
                        ))
            else:
                if len(idxs) < self.batch_size // 2:
                    additional_needed = self.batch_size // 2 - len(idxs)
                    if len(self.dataset) > 0:
                        additional_idxs = random.sample(
                            range(len(self.dataset)),
                            min(additional_needed, len(self.dataset))
                        )
                        idxs.extend(additional_idxs)

            indexes.append(idxs)

        for idx_batch in indexes:
            if len(idx_batch) > 0:
                yield idx_batch

    def __len__(self):
        if (self.dataset.type == 'unlabeled'
                and self.dataset.pseudo_labels
                and not any(self.dataset.pseudo_labels)):
            return 0
        return len(self.label_sampler)
