import argparse
import datetime
import os
from itertools import islice

import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from architecture import model_generator
from hsi_dataset import TrainDataset, ValidDataset
from torch.autograd import Variable
from torch.utils.data import DataLoader
from utils import (
    AverageMeter,
    Loss_MRAE,
    Loss_PSNR,
    Loss_RMSE,
    create_scheduler,
    initialize_logger,
    save_checkpoint,
    time2file_name,
)

parser = argparse.ArgumentParser(description="Spectral Recovery Toolbox")
parser.add_argument('--method', type=str, default='mst_plus_plus')
parser.add_argument('--pretrained_model_path', type=str, default=None,
                    help='resume a training checkpoint or initialize from model weights')
parser.add_argument("--batch_size", type=int, default=20, help="batch size")
parser.add_argument("--end_epoch", type=int, default=300, help="target epoch, including completed epochs")
parser.add_argument("--init_lr", type=float, default=4e-4, help="initial learning rate")
parser.add_argument("--outf", type=str, default='./exp/mst_plus_plus/', help='path log files')
parser.add_argument("--data_root", type=str, default='../dataset/')
parser.add_argument("--patch_size", type=int, default=128, help="patch size")
parser.add_argument("--stride", type=int, default=8, help="stride")
parser.add_argument("--gpu_id", type=str, default='0', help='path log files')
opt = parser.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id

# iterations
per_epoch_iteration = 1000
total_iteration = per_epoch_iteration * opt.end_epoch

# Read the checkpoint once, before loading the dataset or allocating GPU memory.
checkpoint = {}
start_iteration = 0
best_mrae = float('inf')
if opt.pretrained_model_path is not None:
    checkpoint = torch.load(opt.pretrained_model_path, map_location='cpu', weights_only=True)
    if 'state_dict' not in checkpoint:
        raise ValueError('Checkpoint is missing model weights (state_dict)')
    if ('iter' in checkpoint) != ('optimizer' in checkpoint):
        raise ValueError('Resuming training requires both iter and optimizer in the checkpoint')
    if 'iter' in checkpoint:
        start_iteration = int(checkpoint['iter'])
        best_mrae = float(checkpoint.get('best_mrae', best_mrae))
        if start_iteration >= total_iteration:
            print(f'Checkpoint already at iteration {start_iteration}, target {total_iteration}. '
                  'No training needed.')
            raise SystemExit(0)
    else:
        print('Loaded model weights only. Starting a new training run at iteration 0.')

# load dataset
print("\nloading dataset ...")
train_data = TrainDataset(data_root=opt.data_root, crop_size=opt.patch_size, bgr2rgb=True, arg=True, stride=opt.stride)
print(f"Iteration per epoch: {len(train_data)}")
val_data = ValidDataset(data_root=opt.data_root, bgr2rgb=True)
print("Validation set samples: ", len(val_data))

# loss function
criterion_mrae = Loss_MRAE()
criterion_rmse = Loss_RMSE()
criterion_psnr = Loss_PSNR()

# model
model = model_generator(opt.method).cuda()
if checkpoint:
    # Load before DataParallel wrapping so checkpoints work across GPU counts.
    model.load_state_dict({k.removeprefix('module.'): v for k, v in checkpoint['state_dict'].items()})
print('Parameters number is ', sum(param.numel() for param in model.parameters()))

# output path
date_time = str(datetime.datetime.now())
date_time = time2file_name(date_time)
opt.outf = opt.outf + date_time
if not os.path.exists(opt.outf):
    os.makedirs(opt.outf)

if torch.cuda.is_available():
    model.cuda()
    criterion_mrae.cuda()
    criterion_rmse.cuda()
    criterion_psnr.cuda()

if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)

optimizer = optim.Adam(model.parameters(), lr=opt.init_lr, betas=(0.9, 0.999))
if 'optimizer' in checkpoint:
    optimizer.load_state_dict(checkpoint['optimizer'])
scheduler = create_scheduler(optimizer, total_iteration, start_iteration, checkpoint.get('scheduler'))
del checkpoint

# logging
log_dir = os.path.join(opt.outf, 'train.log')
logger = initialize_logger(log_dir)

if start_iteration:
    message = (f'Resuming at iteration {start_iteration}/{total_iteration}, '
               f'next lr={scheduler.get_last_lr()[0]:.9f}')
    print(message)
    logger.info(message)


def main(iteration=0, record_mrae_loss=float('inf')):
    cudnn.benchmark = True
    resuming = iteration > 0
    while iteration < total_iteration:
        model.train()
        losses = AverageMeter()
        train_loader = DataLoader(dataset=train_data, batch_size=opt.batch_size, shuffle=True, num_workers=2,
                                  pin_memory=True, drop_last=True)
        val_loader = DataLoader(dataset=val_data, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
        # Keep full loader passes for fresh runs, but cap a restart at the remaining steps.
        if resuming:
            train_loader = islice(train_loader, total_iteration - iteration)
        for images, labels in train_loader:
            labels = labels.cuda()
            images = images.cuda()
            images = Variable(images)
            labels = Variable(labels)
            lr = optimizer.param_groups[0]['lr']
            optimizer.zero_grad()
            output = model(images)
            loss = criterion_mrae(output, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.update(loss.data)
            iteration = iteration+1
            if iteration % 20 == 0:
                print('[iter:%d/%d],lr=%.9f,train_losses.avg=%.9f'
                      % (iteration, total_iteration, lr, losses.avg))
            if iteration % 1000 == 0:
                mrae_loss, rmse_loss, psnr_loss = validate(val_loader, model)
                print(f'MRAE:{mrae_loss}, RMSE: {rmse_loss}, PNSR:{psnr_loss}')
                # Save model
                if torch.abs(mrae_loss - record_mrae_loss) < 0.01 or mrae_loss < record_mrae_loss or iteration % 5000 == 0:
                    print(f'Saving to {opt.outf}')
                    record_mrae_loss = min(record_mrae_loss, mrae_loss.item())
                    save_checkpoint(opt.outf, iteration // 1000, iteration, model, optimizer,
                                    scheduler, record_mrae_loss)
                # print loss
                print(" Iter[%06d], Epoch[%06d], learning rate : %.9f, Train MRAE: %.9f, Test MRAE: %.9f, "
                      "Test RMSE: %.9f, Test PSNR: %.9f " % (iteration, iteration//1000, lr, losses.avg, mrae_loss, rmse_loss, psnr_loss))
                logger.info(" Iter[%06d], Epoch[%06d], learning rate : %.9f, Train Loss: %.9f, Test MRAE: %.9f, "
                      "Test RMSE: %.9f, Test PSNR: %.9f " % (iteration, iteration//1000, lr, losses.avg, mrae_loss, rmse_loss, psnr_loss))
    return 0

# Validate
def validate(val_loader, model):
    was_training = model.training
    model.eval()
    losses_mrae = AverageMeter()
    losses_rmse = AverageMeter()
    losses_psnr = AverageMeter()
    for i, (input, target) in enumerate(val_loader):
        input = input.cuda()
        target = target.cuda()
        with torch.no_grad():
            # compute output
            if opt.method == 'awan':
                # Match the validation script's center region without full-frame attention.
                output = model(input[:, :, 118:-118, 118:-118])
                output = output[:, :, 10:-10, 10:-10]
            else:
                output = model(input)
                output = output[:, :, 128:-128, 128:-128]
            target = target[:, :, 128:-128, 128:-128]
            loss_mrae = criterion_mrae(output, target)
            loss_rmse = criterion_rmse(output, target)
            loss_psnr = criterion_psnr(output, target)
        # record loss
        losses_mrae.update(loss_mrae.data)
        losses_rmse.update(loss_rmse.data)
        losses_psnr.update(loss_psnr.data)
    model.train(was_training)
    return losses_mrae.avg, losses_rmse.avg, losses_psnr.avg

if __name__ == '__main__':
    main(start_iteration, best_mrae)
    print(torch.__version__)