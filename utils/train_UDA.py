import torch
import torch.nn as nn
from loader.sampler import LabelSampler
from loader.data_loader import load_data_for_MultiDA
import time
import os
import torch.nn.functional as F
import math
from utils.eval import test, predict
from utils import globalvar as gl

# Evaluate target-domain classification performance.
def test_enhanced(model, loader):

    DEVICE = gl.get_value('DEVICE')
    logger = gl.get_value('logger')

    model.eval()
    total_loss, correct = 0, 0
    size = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            outputs = model.get_fc_features(inputs)

            if hasattr(model, 'use_edl') and model.use_edl:

                loss = -torch.log(outputs[range(len(labels)), labels] + 1e-7).mean()
            else:
                loss = criterion(outputs, labels)

            preds = torch.max(outputs, 1)[1]
            total_loss += loss.item() * inputs.size(0)
            correct += torch.sum(preds == labels.data).item()
            size += inputs.size(0)

    avg_loss = total_loss / size
    avg_acc = 100.0 * float(correct) / size

    logger.info(f'Test set: Average loss: {avg_loss:.6f}, Accuracy: {correct}/{size} ({avg_acc:.2f}%)')

    if hasattr(logger, 'handlers'):
        for handler in logger.handlers:
            handler.flush()

    return avg_loss, avg_acc

# Collect target predictions and their uncertainty estimates.
def predict_enhanced(model, loader):

    DEVICE = gl.get_value('DEVICE')
    logger = gl.get_value('logger')

    model.eval()
    labels = []
    uncertainties = []

    with torch.no_grad():

        for inputs, _ in loader:
            inputs = inputs.to(DEVICE)

            probs, uncertainty = model.get_fc_features(
                inputs,
                return_uncertainty=True
            )

            preds = torch.max(probs, 1)[1].tolist()

            labels += preds
            uncertainties.extend(uncertainty.reshape(-1).cpu().tolist())

    import numpy as np
    uncertainties_array = np.array(uncertainties)

    return labels, uncertainties

def train_for_UDA_enhanced(args, model, optimizer, dataloaders):

    logger = gl.get_value('logger')
    writer = gl.get_value('writer')

    save_dir = './save'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        logger.info(f"Created directory: {save_dir}")

    record_steps = 100
    pretrain = True
    DEVICE = gl.get_value('DEVICE')
    criterion = nn.CrossEntropyLoss()
    start_time = time.time()

    avg_cls_loss, avg_edl_nll_loss, avg_edl_kl_loss = 0, 0, 0
    avg_div_loss, avg_total_loss = 0, 0
    early, best_acc, num_step = 0, 0, 0
    all_break = False

    use_edl = hasattr(model, 'use_edl') and model.use_edl
    edl_weight = 1.0
    kl_annealing_step = args.start_train

    use_mi = hasattr(model, 'use_mi') and model.use_mi
    MI_BASE_WEIGHT = 0.5

    logger.info("=" * 80)
    logger.info("Starting Enhanced Training with Dynamic Classifier + EDL + MI")
    logger.info(f"Using EDL: {use_edl}")
    logger.info(f"Using MI: {use_mi}")
    if use_mi:
        logger.info(f"MI base weight: {MI_BASE_WEIGHT}")
    logger.info(f"Z_dim (HyperNetwork): {model.z_dim if hasattr(model, 'z_dim') else 'N/A'}")
    logger.info("=" * 80)

    # Initialize domain iterators for each training epoch.
    for epoch in range(1, args.epochs + 1):
        model.train()
        data_iter, num = [], []

        for data_loader in dataloaders['src_train']:
            data_iter.append(iter(data_loader))
            num.append(len(data_loader.dataset))
        max_num = max(num)
        data_tar_iter = iter(dataloaders['tar_train'])

        for step in range(0, max_num):
            if pretrain and step > 0 and (step - 1) % len(dataloaders['tar_train']) == 0:
                data_tar_iter = iter(dataloaders['tar_train'])

            # Combine labeled batches from all source domains.
            src_data_list, src_label_list = [], []
            for src_data in data_iter:
                inputs, labels = next(src_data)
                src_data_list.append(inputs)
                src_label_list.append(labels)

            data_src = torch.cat(src_data_list)
            label_src = torch.cat(src_label_list)
            data_src, label_src = data_src.to(DEVICE), label_src.to(DEVICE)

            tar_dataset = dataloaders['tar_train'].dataset
            if (not pretrain and tar_dataset.pseudo_labels
                    and not any(tar_dataset.pseudo_labels)):
                data_tar = None
            else:
                data_tar, _ = next(data_tar_iter)
                data_tar = data_tar.to(DEVICE)

            # Assign domain identifiers for mutual-information estimation.
            domain_label_list = []
            for j in range(len(dataloaders['src_train'])):
                domain_label_list.append(torch.full((len(src_label_list[j]), 1), j))
            if data_tar is not None:
                domain_label_list.append(torch.full((data_tar.size(0), 1), j + 1))
            domain_label = torch.cat(domain_label_list).to(DEVICE)

            outputs, div_loss = model(data_src, data_tar, label_src, domain_label)

            # Compute evidential losses and gradually introduce adaptation.
            if use_edl and hasattr(model, 'edl_criterion'):

                loss_nll, loss_kl = model.edl_criterion(outputs, label_src)
                loss_kl = loss_kl / args.num_class

                kl_weight = min(1.0, num_step / kl_annealing_step) if num_step < kl_annealing_step else 1.0

                if num_step <= args.start_train:

                    loss = edl_weight * (1.0 * loss_nll + kl_weight * loss_kl)
                else:

                    lambd = 2 / (1 + math.exp(-10 * (num_step - args.start_train) / args.lambd_step)) - 1

                    if use_mi:
                        loss = edl_weight * (1.0 * loss_nll + kl_weight * loss_kl) + MI_BASE_WEIGHT * lambd * div_loss
                    else:
                        loss = edl_weight * (1.0 * loss_nll + kl_weight * loss_kl)

                avg_edl_nll_loss += loss_nll.item()
                avg_edl_kl_loss += loss_kl.item()
            else:

                cls_loss = criterion(outputs, label_src)
                if num_step <= args.start_train:
                    loss = cls_loss
                else:
                    lambd = 2 / (1 + math.exp(-10 * (num_step - args.start_train) / args.lambd_step)) - 1

                    if use_mi:
                        loss = cls_loss + MI_BASE_WEIGHT * lambd * div_loss
                    else:
                        loss = cls_loss

                avg_cls_loss += cls_loss.item()

            # Update model parameters with gradient clipping.
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=50.0)
            optimizer.step()

            with torch.no_grad():
                avg_div_loss += div_loss.item()
                avg_total_loss += loss.item()

            num_step += 1

            if num_step % record_steps == 0:
                if use_edl:
                    if use_mi:
                        if num_step > args.start_train:
                            actual_mi_weight = MI_BASE_WEIGHT * lambd
                            logger.info(
                                f'Step: [{num_step}/{args.steps}] '
                                f'EDL_NLL: {avg_edl_nll_loss / record_steps:.4f} '
                                f'EDL_KL: {avg_edl_kl_loss / record_steps:.4f} '
                                f'MI_loss: {avg_div_loss / record_steps:.4f} '
                                f'Total: {avg_total_loss / record_steps:.4f} '
                                f'KL_weight: {kl_weight:.3f} '
                                f'MI_weight: {actual_mi_weight:.3f}'
                            )
                        else:
                            logger.info(
                                f'Step: [{num_step}/{args.steps}] '
                                f'EDL_NLL: {avg_edl_nll_loss / record_steps:.4f} '
                                f'EDL_KL: {avg_edl_kl_loss / record_steps:.4f} '
                                f'Total: {avg_total_loss / record_steps:.4f} '
                                f'KL_weight: {kl_weight:.3f} '
                            )
                    else:
                        logger.info(
                            f'Step: [{num_step}/{args.steps}] '
                            f'EDL_NLL: {avg_edl_nll_loss / record_steps:.4f} '
                            f'EDL_KL: {avg_edl_kl_loss / record_steps:.4f} '
                            f'Total: {avg_total_loss / record_steps:.4f} '
                            f'KL_weight: {kl_weight:.3f}'
                        )

                    writer.add_scalar('Loss/edl_nll', avg_edl_nll_loss / record_steps, num_step)
                    writer.add_scalar('Loss/edl_kl', avg_edl_kl_loss / record_steps, num_step)
                    writer.add_scalar('Parameter/kl_weight', kl_weight, num_step)
                    avg_edl_nll_loss = 0
                    avg_edl_kl_loss = 0
                else:
                    if use_mi:
                        if num_step > args.start_train:
                            actual_mi_weight = MI_BASE_WEIGHT * lambd
                            logger.info(
                                f'Step: [{num_step}/{args.steps}] '
                                f'Cls_loss: {avg_cls_loss / record_steps:.4f} '
                                f'MI_loss: {avg_div_loss / record_steps:.4f} '
                                f'Total: {avg_total_loss / record_steps:.4f} '
                                f'MI_weight: {actual_mi_weight:.3f}'
                            )
                        else:
                            logger.info(
                                f'Step: [{num_step}/{args.steps}] '
                                f'Cls_loss: {avg_cls_loss / record_steps:.4f} '
                                f'Total: {avg_total_loss / record_steps:.4f} '
                            )
                    else:
                        logger.info(
                            f'Step: [{num_step}/{args.steps}] '
                            f'Cls_loss: {avg_cls_loss / record_steps:.4f} '
                            f'Total: {avg_total_loss / record_steps:.4f}'
                        )

                    writer.add_scalar('Loss/cls_loss', avg_cls_loss / record_steps, num_step)
                    avg_cls_loss = 0

                if use_mi:
                    writer.add_scalar('Loss/mi_loss', avg_div_loss / record_steps, num_step)
                    if num_step > args.start_train:
                        actual_mi_weight = MI_BASE_WEIGHT * lambd
                        writer.add_scalar('Parameter/mi_actual_weight', actual_mi_weight, num_step)

                writer.add_scalar('Loss/total_loss', avg_total_loss / record_steps, num_step)

                if num_step > args.start_train:
                    lambd = 2 / (1 + math.exp(-10 * (num_step - args.start_train) / args.lambd_step)) - 1
                    writer.add_scalar('Parameter/lambda', lambd, num_step)

                avg_div_loss = 0
                avg_total_loss = 0

            # Evaluate the model and save improved checkpoints.
            if num_step % args.save_steps == 0:
                logger.info("-" * 60)
                logger.info(f'Evaluation at step: [{num_step}/{args.steps}]')

                with torch.no_grad():
                    loss_tar, acc_tar = test_enhanced(model, dataloaders['tar_test'])

                writer.add_scalar('Validation/loss', loss_tar, num_step)
                writer.add_scalar('Validation/accuracy', acc_tar, num_step)

                if best_acc < acc_tar:
                    best_acc = acc_tar
                    logger.info(f' New best accuracy: {best_acc:.2f}%')

                    mi_suffix = "_MI" if use_mi else "_NoMI"
                    save_path = f'./save/best_Enhanced_MIEM_{args.source}to{args.target}_seed{args.seed}{mi_suffix}.pth'

                    torch.save(model.state_dict(), save_path)
                    logger.info(f'Model saved to {save_path}')
                    early = 0
                else:
                    early += 1

                if early > args.patience:
                    logger.info('Early stopping triggered')
                    all_break = True
                    break
                logger.info("-" * 60)

            # Switch from pretraining to class-aware adaptation.
            if num_step == args.start_train:
                pretrain = False
                logger.info("=" * 60)
                logger.info(f'Switching from pretraining to adaptation at step {num_step}')
                logger.info("=" * 60)

                select_class_num = args.batch_size // 2
                while select_class_num > args.num_class:
                    select_class_num //= 2
                label_sampler = LabelSampler(args.update_steps, args.num_class, select_class_num)
                dataloaders['src_train'], dataloaders['tar_train'] = load_data_for_MultiDA(
                    args, args.root_dir, args.dataset, args.source, args.target,
                    args.batch_size, label_sampler, pretrain=False
                )

            # Refresh target pseudo-labels and rebuild sampling iterators.
            if num_step % args.update_steps == 0 and num_step >= args.start_train:
                logger.info("-" * 60)
                logger.info(f' Updating pseudo labels at step {num_step}')

                pseudo_labels, uncertainties = predict_enhanced(
                    model,
                    dataloaders['tar_test']
                )

                dataloaders['tar_train'].dataset.update_pseudo_labels(
                    pseudo_labels,
                    uncertainties=uncertainties,
                    step=num_step,
                    uncertainty_threshold=0.5
                )

                dataloaders['tar_train'].batch_sampler.label_sampler.set_batch_num(args.update_steps)

                for data_loader in dataloaders['src_train']:
                    data_loader.batch_sampler.label_sampler.set_batch_num(args.update_steps)

                data_iter, num = [], []
                for data_loader in dataloaders['src_train']:
                    data_iter.append(iter(data_loader))
                    num.append(len(data_loader.dataset))
                max_num = max(num)
                data_tar_iter = iter(dataloaders['tar_train'])
                logger.info("-" * 60)

        if all_break:
            break

    logger.info("=" * 80)
    logger.info('Training completed!')
    logger.info(f'Best accuracy: {best_acc:.2f}%')
    time_pass = time.time() - start_time
    logger.info(
        f'Training {epoch} epochs completed in '
        f'{time_pass // 3600:.0f}h {time_pass % 3600 // 60:.0f}m {time_pass % 60:.0f}s'
    )
    logger.info("=" * 80)

    writer.close()
