import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import os
from torch.utils.data import Dataset, DataLoader
import cv2
import pywt
import segmentation_models_pytorch as smp
from PIL import Image
import torchvision.transforms as transforms
import time
import random
import torchinfo
from torchvision.transforms import functional as F


def sobel_channel(img):
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(gx**2 + gy**2)
    grad = cv2.normalize(grad, None, 0, 1, cv2.NORM_MINMAX)
    return grad

def haar_channel(img):
    coeffs2 = pywt.dwt2(img, 'haar')
    LL, (LH, HL, HH) = coeffs2
    details = np.maximum.reduce([np.abs(LH), np.abs(HL), np.abs(HH)])
    details = cv2.resize(details, img.shape[::-1], interpolation=cv2.INTER_LINEAR)
    details = cv2.normalize(details, None, 0, 1, cv2.NORM_MINMAX)
    return details

def fft_highpass_channel(img, r=30):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    h, w = img.shape
    mask = np.ones((h, w), np.uint8)
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    mask_area = (x - cx) ** 2 + (y - cy) ** 2 <= r*r
    mask[mask_area] = 0
    fshift = fshift * mask
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    img_back = (img_back - img_back.min()) / (img_back.max() - img_back.min() + 1e-8)
    return img_back

def pixelated_channel(img, f=8):
    h, w = img.shape
    small = cv2.resize(img, (w//f, h//f), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return (pixelated - pixelated.min()) / (pixelated.max() - pixelated.min() + 1e-8)

def clahe_channel(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img8 = np.uint8(img * 255)
    out = clahe.apply(img8)
    return out.astype(np.float32) / 255.0

def distance_channel(img):
    edges = cv2.Canny(np.uint8(img * 255), 50, 150)
    inv_edges = cv2.bitwise_not(edges)
    dist = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 5)
    dist = (dist - dist.min()) / (dist.max() - dist.min() + 1e-8)
    return dist

def mcia_7channels(img):
    channels = [
        img,
        sobel_channel(img),
        haar_channel(img),
        fft_highpass_channel(img),
        pixelated_channel(img),
        clahe_channel(img),
        distance_channel(img)
    ]
    stacked = np.stack(channels, axis=0)
    return torch.from_numpy(stacked.astype(np.float32))

class JointCompose:
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, image, mask):
        for t in self.transforms:
            image, mask = t(image, mask)
        return image, mask

class RandomHorizontalFlipBoth:
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, img, mask):
        if random.random() < self.p:
            img = F.hflip(img)
            mask = F.hflip(mask)
        return img, mask

class RandomVerticalFlipBoth:
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, img, mask):
        if random.random() < self.p:
            img = F.vflip(img)
            mask = F.vflip(mask)
        return img, mask
    
    
    
class TopielecDataset(Dataset):
    def __init__(self, root_dir, split="train"):
        self.joint_transform = JointCompose([
            RandomHorizontalFlipBoth(p=0.5),
            RandomVerticalFlipBoth(p=0.5),
        ])
        self.split = split
        self.image_transform = transforms.Compose([
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
        ])
        self.images_dir = os.path.join(root_dir, split, 'images')
        self.masks_dir = os.path.join(root_dir, split, 'masks')
        
        self.image_filenames = [f for f in os.listdir(self.images_dir) 
                               if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.image_filenames.sort()

        self.images, self.masks = [], []
        for path in self.image_filenames:
            image = os.path.join(self.images_dir, path)
            mask = os.path.join(self.masks_dir, path)

            img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)/255.0
            img = mcia_7channels(img)

            msk = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
            
            self.images.append(img)
            self.masks.append(msk)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        images = self.images[idx]
        masks = self.masks[idx]
        masks = transforms.ToTensor()(masks)
        if self.split == "train":
            images, masks = self.joint_transform(images, masks)
        files = self.image_filenames[idx]

        return images, masks, files
    
    
    
def dice_coefficient(preds, targets, eps=1e-7):
    # preds, targets: (B, H, W) float (0/1)
    intersection = (preds * targets).sum(dim=(1,2))
    union = preds.sum(dim=(1,2)) + targets.sum(dim=(1,2))
    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean().item()

def iou_score(preds, targets, eps=1e-7):
    intersection = (preds * targets).sum(dim=(1,2))
    union = (preds + targets).clamp(0,1).sum(dim=(1,2)) - intersection
    iou = (intersection + eps) / (union + intersection + eps)
    return iou.mean().item()


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    epoch_loss = 0.0
    epoch_dice = 0.0
    epoch_iou = 0.0

    for images, masks, idxs in dataloader:
        masks = (masks > 0.5).to(float)
        
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        outputs = outputs.squeeze(1)
        loss = criterion(outputs, masks.squeeze(1))
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * images.size(0)

        preds = (torch.sigmoid(outputs) > 0.5).float()
        targets = masks.squeeze(1)
        epoch_dice += dice_coefficient(preds, targets) * images.size(0)
        epoch_iou  += iou_score(preds, targets) * images.size(0)
        
    N = len(dataloader.dataset)
    avg_loss = epoch_loss / N
    avg_dice = epoch_dice / N
    avg_iou  = epoch_iou  / N
    return avg_loss, avg_dice, avg_iou


def evaluate(model, dataloader, criterion, device):
    model.eval()
    epoch_loss = 0.0
    epoch_dice = 0.0
    epoch_iou = 0.0
    with torch.no_grad():
        for images, masks, idxs in dataloader:
            masks = (masks > 0.5).to(float)
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            outputs = outputs.squeeze(1)
            loss = criterion(outputs, masks.squeeze(1))
            epoch_loss += loss.item() * images.size(0)

            preds = (torch.sigmoid(outputs) > 0.5).float()
            targets = masks.squeeze(1)
            epoch_dice += dice_coefficient(preds, targets) * images.size(0)
            epoch_iou  += iou_score(preds, targets) * images.size(0)

    N = len(dataloader.dataset)
    avg_loss = epoch_loss / N
    avg_dice = epoch_dice / N
    avg_iou  = epoch_iou  / N
    return avg_loss, avg_dice, avg_iou


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding, dilation=dilation,
                            groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        return self.act(self.bn(x))

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels//reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels//reduction, channels, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.se(x)

class CrossScaleSkipLite(nn.Module):
    def __init__(self, in_channels_list, Cr=32, atrous_rates=(1,2,4)):
        super().__init__()
        self.in_chs = in_channels_list
        self.Cr = Cr
        self.total_C = 4 * Cr

        # 1x1 reduce each skip to Cr channels
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ci, Cr, 1, bias=False),
                nn.BatchNorm2d(Cr),
                nn.ReLU(inplace=True)
            ) for ci in in_channels_list
        ])

        # Atrous multi-branch fusion
        self.atrous_branches = nn.ModuleList([
            DepthwiseSeparableConv(self.total_C, self.total_C, dilation=r)
            for r in atrous_rates
        ])
        self.bottleneck = nn.Sequential(
            nn.Conv2d(self.total_C * len(atrous_rates), self.total_C, 1, bias=False),
            nn.BatchNorm2d(self.total_C),
            nn.ReLU(inplace=True)
        )

        # Channel recalibration (SE)
        self.se = SEBlock(self.total_C, reduction=8)

        # Back projections to match original skip channels
        self.proj_back = nn.ModuleList([
            nn.Conv2d(Cr, ci, 1, bias=False) if Cr != ci else nn.Identity()
            for ci in in_channels_list
        ])

    def forward(self, features):
        assert len(features) == 4
        f1, f2, f3, f4 = features
        _, _, Ht, Wt = f4.shape
        Ht,Wt=64,64

        # project + resize
        proj_resized = []
        for fi, proj in zip(features, self.projs):
            x = proj(fi)
            if x.shape[2:] != (Ht, Wt):
                x = nn.functional.interpolate(x, size=(Ht, Wt), mode='bilinear', align_corners=False)
            proj_resized.append(x)

        x = torch.cat(proj_resized, dim=1)  # (B, total_C, Ht, Wt)

        # multi-branch atrous
        outs = [branch(x) for branch in self.atrous_branches]
        x = torch.cat(outs, dim=1)
        x = self.bottleneck(x)

        # SE recalibration
        x = self.se(x)

        # split back and upsample
        out_feats = []
        start = 0
        for orig, proj_back in zip(features, self.proj_back):
            _, _, Hi, Wi = orig.shape
            block = x[:, start:start + self.Cr, :, :]
            start += self.Cr
            if (Hi, Wi) != (Ht, Wt):
                block = nn.functional.interpolate(block, size=(Hi, Wi), mode='bilinear', align_corners=False)
            block = proj_back(block)
            out_feats.append(orig + block)  # residual add
        return out_feats

class CustomUnet(smp.Unet):
    def __init__(self, use_skip=False, skip_type="lite", **kwargs):
        super().__init__(**kwargs)
        in_chs = self.encoder.out_channels[-4:]
        if skip_type == "lite":
            self.cross_skip = CrossScaleSkipLite(in_chs, Cr=16)
        self.use_skip = use_skip

    def forward(self, x):
        features = self.encoder(x)   # list
        if self.use_skip:
            refined = self.cross_skip(features[-4:])
            features = features[:-4] + refined
        decoder_output = self.decoder(features)
        masks = self.segmentation_head(decoder_output)
        return masks

   

def do_train(p1, p2):
    train_dataset = TopielecDataset(p1, split="train")
    test_dataset = TopielecDataset(p1, split="test")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, drop_last=False)

    runs = 3
    device = "cuda"
    num_epochs = 500
    path_to_save = p2

    for i in range(1000, 1000 + runs):
        tmp_path = os.path.join(path_to_save, f"{i}")
        os.mkdir(tmp_path)
        model  = CustomUnet(encoder_name="efficientnet-b0", in_channels=7, classes=1, encoder_weights="imagenet", use_skip=True).to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        
                
        train_losses, train_dices, train_ious = [], [], []
        test_losses, test_dices, test_ious = [], [], []
        
        for epoch in range(num_epochs):
            start = time.time()
            train_loss, train_dice, train_iou = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_dice, val_iou = evaluate(model, test_loader, criterion, device)
            stop = time.time()
            print(
                f"Epoch {epoch+1}/{num_epochs}\n"
                f"  Train: loss={train_loss:.4f} dice={train_dice:.4f} iou={train_iou:.4f}\n"
                f"  Val:   loss={val_loss:4f} dice={val_dice:.4f} iou={val_iou:.4f}\n"
                f"  Time: {stop - start:.1f} sec"
            )
            train_losses.append(train_loss)
            train_dices.append(train_dice)
            train_ious.append(train_iou)
            test_losses.append(val_loss)
            test_dices.append(val_dice)
            test_ious.append(val_iou)
                
            if val_dice >= test_dices[-1]:
                checkpoint = {
                        'epoch': epoch + 1,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                    }
                torch.save(checkpoint, os.path.join(tmp_path, f'best_dice.pth'))

            if val_iou >= test_ious[-1]:
                checkpoint = {
                        'epoch': epoch + 1,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                    }
                torch.save(checkpoint, os.path.join(tmp_path, f'best_iou.pth'))

        np.save(os.path.join(tmp_path, "train_loss.npy"), np.array(train_losses))
        np.save(os.path.join(tmp_path, "train_dice.npy"), np.array(train_dices))
        np.save(os.path.join(tmp_path, "train_iou.npy"), np.array(train_ious))

        np.save(os.path.join(tmp_path, "test_loss.npy"), np.array(test_losses))
        np.save(os.path.join(tmp_path, "test_dice.npy"), np.array(test_dices))
        np.save(os.path.join(tmp_path, "test_iou.npy"), np.array(test_ious))



    
def main():
    a = [
        # 'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_data\CleanedSDVD',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_data/CleanedSDVD_aug1_num1',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_data/CleanedSDVD_aug1_num2',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_data/CleanedSDVD_aug1_num3',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_data/CleanedSDVD_aug1_num4',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_data/CleanedSDVD_aug1_num5',
         'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/SDVD_data/SDVD_aug1_num2',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/SDVD_data/SDVD_aug1_num4',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/ExtendedSDVD_data/ExtendedSDVD_aug1_num1',
         ]
    # a = ['E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/ExtendedSDVD_data/ExtendedSDVD',]
    # b = ['E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/test_cleanedsdvd_16_64',]
    b = [
        # 'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_all_results/CleanedSDVD_results_False',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_all_results/CleanedSDVD_results_11_False',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_all_results/CleanedSDVD_results_12_False',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_all_results/CleanedSDVD_results_13_False',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_all_results/CleanedSDVD_results_14_False',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/CleanedSDVD_all_results/CleanedSDVD_results_15_False',
         'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/test_sdvd_16_64_true_12',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/SDVD_all_results/SDVD_results_14_False',
        #  'E:/Projekty/Topielce/SDVDs-Sonar-Drowned-Victim-Datasets-v2.0.1/AJaszcz-SDVDs-Sonar-Drowned-Victim-Datasets-466faef/SDVDs/Official_Datasets_Outputs/ExtendedSDVD_all_results/ExtendedSDVD_results_11_False',
         ]
    for i in range(len(a)):
        do_train(a[i], b[i])
    
if __name__ == "__main__":
    main()