import numpy as np
import os
import random
import torch
from PIL import Image
from utils import globalvar as gl

class ImageList(torch.utils.data.Dataset):
    def __init__(self, file_name, root_dir, transform=None, type=None):
        super(ImageList, self).__init__()
        self.transform = transform
        self.type = type
        self.images, self.labels = [], []
        self.class_labels = []
        self.pseudo_labels = []

        self.pseudo_labels_history = []
        self.max_history = 3

        with open(file_name, 'r') as f:
            lines = f.readlines()
            for item in lines:
                line = item.strip().split(' ')
                self.images.append(os.path.join(root_dir, line[0]))
                self.labels.append(int(line[1].strip()))
        self.class_num = len(set(self.labels))
        self.class_labels = [[] for i in range(self.class_num)]
        for idx, label in enumerate(self.labels):
            self.class_labels[label].append(idx)

    def __getitem__(self, index):
        image = self.images[index]
        target = self.labels[index]
        img = Image.open(image).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, target

    def __len__(self):
        return len(self.images)

    def get_valid_indices(self):
        return [idx for class_indices in self.pseudo_labels for idx in class_indices]

    def get_indexes_by_labels(self, labels, per_num):
        indexes = []
        if self.type == 'labeled':
            for label in labels:

                if len(self.class_labels[label]) == 0:
                    continue

                idx = random.sample(self.class_labels[label],
                                    per_num if len(self.class_labels[label]) > per_num else len(
                                        self.class_labels[label]))
                indexes += idx
        elif self.type == 'unlabeled':
            if len(self.pseudo_labels) == 0:
                raise ValueError('pseudo_labels computed error')
            else:
                for label in labels:

                    if len(self.pseudo_labels[label]) == 0:
                        continue

                    idx = random.sample(self.pseudo_labels[label],
                                        per_num if len(self.pseudo_labels[label]) > per_num else len(
                                            self.pseudo_labels[label]))
                    indexes += idx

        if len(indexes) == 0:
            logger = gl.get_value('logger')
            if self.type == 'unlabeled':
                pool = self.get_valid_indices()
                if logger:
                    logger.warning('All requested labels are empty, sampling from valid pseudo labels')
            else:
                pool = range(len(self.labels))
                if logger:
                    logger.warning(f'All requested labels are empty, using random sampling')
            num_samples = min(per_num * len(labels), len(pool))
            indexes = random.sample(pool, num_samples)

        return indexes

    def update_pseudo_labels(self, labels, uncertainties=None, step=0, uncertainty_threshold=0.5):

        logger = gl.get_value('logger')
        writer = gl.get_value('writer')

        if len(self.labels) != len(labels):
            raise ValueError('Error! len of pseudo labels is not equal to len of labels!')

        if uncertainties is not None:
            if len(uncertainties) != len(labels):
                raise ValueError('Error! len of uncertainties is not equal to len of labels!')

            logger.info(f'')
            logger.info(f'━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━')
            logger.info(f'🔍 UNCERTAINTY-BASED PSEUDO LABEL FILTERING')
            logger.info(f'━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━')
            logger.info(f'Uncertainty threshold: {uncertainty_threshold}')

            total_samples = len(labels)
            accepted_samples = sum(1 for u in uncertainties if u < uncertainty_threshold)
            rejected_samples = total_samples - accepted_samples
            acceptance_rate = accepted_samples / total_samples * 100

            logger.info(f'')

            filtered_labels = []
            for idx, (label, uncertainty) in enumerate(zip(labels, uncertainties)):
                if uncertainty < uncertainty_threshold:

                    filtered_labels.append(label)
                else:

                    filtered_labels.append(-1)

            labels = filtered_labels

            logger.info(f'')
            logger.info(f'📈 Per-Class Statistics:')
            logger.info(f'{"Class":<8} {"Accepted":<12} {"Mean U":<10} {"Std U":<10}')
            logger.info(f'{"-" * 8} {"-" * 12} {"-" * 10} {"-" * 10}')

            uncertainties_array = np.array(uncertainties)
            original_labels = [l if l != -1 else None for l in labels]

            for class_id in range(self.class_num):

                class_indices = [i for i, l in enumerate(labels) if
                                 (l == class_id or (labels[i] == -1 and
                                                    original_labels[i] == class_id))]

                if len(class_indices) > 0:
                    class_uncertainties = uncertainties_array[class_indices]
                    class_accepted = sum(1 for i in class_indices if labels[i] == class_id)
                    class_total = len(class_indices)

                    logger.info(
                        f'{class_id:<8} '
                        f'{class_accepted}/{class_total:<9} '
                        f'{class_uncertainties.mean():<10.3f} '
                        f'{class_uncertainties.std():<10.3f}'
                    )

            logger.info(f'━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━')

        new_pseudo_labels = [[] for i in range(self.class_num)]
        for idx, label in enumerate(labels):
            if label != -1:
                new_pseudo_labels[label].append(idx)

        empty_classes = sum(1 for i in range(self.class_num) if len(new_pseudo_labels[i]) == 0)

        collapse_threshold = self.class_num - 2
        is_collapsed = empty_classes >= collapse_threshold

        if is_collapsed:
            logger.warning(f'')
            logger.warning(f'⚠️  PSEUDO LABEL COLLAPSE DETECTED at step {step}!')
            logger.warning(f'Empty classes: {empty_classes}/{self.class_num}')
            logger.warning(f'Distribution: {[(i, len(new_pseudo_labels[i])) for i in range(self.class_num)]}')

            if len(self.pseudo_labels_history) > 0:
                logger.info('Using historical pseudo labels for recovery...')
                self.pseudo_labels = self.pseudo_labels_history[-1].copy()
                logger.info('Recovered pseudo label distribution:')
                logger.info(f'{[(i, len(self.pseudo_labels[i])) for i in range(self.class_num)]}')
            else:

                logger.warning('No history available. Keeping current pseudo labels.')
                self.pseudo_labels = new_pseudo_labels

            if hasattr(logger, 'handlers'):
                for handler in logger.handlers:
                    handler.flush()

            if writer is not None:
                writer.add_scalar('PseudoLabels/collapse_event', 1.0, step)
                writer.add_scalar('PseudoLabels/empty_classes', empty_classes, step)

            return

        self.pseudo_labels = new_pseudo_labels

        if empty_classes < 2:
            self.pseudo_labels_history.append([lst.copy() for lst in self.pseudo_labels])
            if len(self.pseudo_labels_history) > self.max_history:
                self.pseudo_labels_history.pop(0)

        correct, total = 0, 0
        for pseudo_label, true_label in zip(labels, self.labels):
            if pseudo_label != -1:
                total += 1
                if pseudo_label == true_label:
                    correct += 1

        len_of_class = []
        for i in range(self.class_num):
            len_of_class.append((i, len(self.pseudo_labels[i])))

        logger.info(f'')
        logger.info(f'📋 Pseudo-label distribution: {len_of_class}')
        if total > 0:
            accuracy = correct / total
            logger.info(f'✅ Pseudo-label accuracy: {accuracy:.1%} (computed on {total} accepted samples)')
        else:
            logger.warning(f'⚠️  No samples accepted! All uncertainties above threshold.')
            accuracy = 0.0

        if uncertainties is not None:
            if writer is not None:
                writer.add_scalar('PseudoLabels/accuracy', accuracy, step)
                writer.add_scalar('PseudoLabels/empty_classes', empty_classes, step)
                writer.add_scalar('PseudoLabels/acceptance_rate', acceptance_rate, step)
                writer.add_scalar('PseudoLabels/mean_uncertainty', np.mean(uncertainties), step)
                writer.add_scalar('PseudoLabels/std_uncertainty', np.std(uncertainties), step)

                for i in range(self.class_num):
                    writer.add_scalar(f'PseudoLabels/class_{i}_count',
                                      len(self.pseudo_labels[i]), step)
        else:

            if writer is not None:
                writer.add_scalar('PseudoLabels/accuracy', accuracy, step)
                writer.add_scalar('PseudoLabels/empty_classes', empty_classes, step)
                for i in range(self.class_num):
                    writer.add_scalar(f'PseudoLabels/class_{i}_count',
                                      len(self.pseudo_labels[i]), step)

        logger.info(f'')

        if hasattr(logger, 'handlers'):
            for handler in logger.handlers:
                handler.flush()
