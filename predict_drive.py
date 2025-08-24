import torch
from torchvision import transforms
from PIL import Image, ImageOps
from utils.train_metrics_4 import metrics

from torch.nn.parallel import DataParallel

import numpy as np
import scipy.misc as misc
import os
import glob

from utils.misc import thresh_OTSU, ReScaleSize, Crop
# from utils.model_eval import eval



DATABASE = 'DRIVE-20250628/'

#
args = {
    'root'     : '/root/assets/' + DATABASE,
    'test_path': '/root/assets/' + DATABASE + 'test/',
    'pred_path': '/root/assets/0721/drive/rms35711-124/' ,
    'img_size' : 512
}

if not os.path.exists(args['pred_path']):
    os.makedirs(args['pred_path'])


def rescale(img):
    w, h = img.size
    min_len = min(w, h)
    new_w, new_h = min_len, min_len
    scale_w = (w - new_w) // 2
    scale_h = (h - new_h) // 2
    box = (scale_w, scale_h, scale_w + new_w, scale_h + new_h)
    img = img.crop(box)
    return img


def ReScaleSize_DRIVE(image, re_size=512):
    w, h = image.size
    min_len = min(w, h)
    new_w, new_h = min_len, min_len
    scale_w = (w - new_w) // 2
    scale_h = (h - new_h) // 2
    box = (scale_w, scale_h, scale_w + new_w, scale_h + new_h)
    image = image.crop(box)
    image = image.resize((re_size, re_size))
    return image  # , origin_w, origin_h


def ReScaleSize_STARE(image, re_size=512):
    w, h = image.size
    max_len = max(w, h)
    new_w, new_h = max_len, max_len
    delta_w = new_w - w
    delta_h = new_h - h
    padding = (delta_w // 2, delta_h // 2, delta_w - (delta_w // 2), delta_h - (delta_h // 2))
    image = ImageOps.expand(image, padding, fill=0)
    # origin_w, origin_h = w, h
    image = image.resize((re_size, re_size))
    return image  # , origin_w, origin_h


def load_nerve():
    test_images = []
    test_labels = []
    for file in glob.glob(os.path.join(args['test_path'], 'orig', '*.tif')):
        basename = os.path.basename(file)
        file_name = basename[:-4]
        image_name = os.path.join(args['test_path'], 'orig', basename)
        label_name = os.path.join(args['test_path'], 'mask2', file_name + '_centerline_overlay.tif')
        test_images.append(image_name)
        test_labels.append(label_name)
    return test_images, test_labels


def load_drive():
    test_images = []
    test_labels = []
    for file in glob.glob(os.path.join(args['test_path'], 'images', '*.tif')):
        basename = os.path.basename(file)
        file_name = basename[:-8]
        image_name = os.path.join(args['test_path'], 'images', basename)
        label_name = os.path.join(args['test_path'], '1st_manual', file_name + 'manual1.gif')
        test_images.append(image_name)
        test_labels.append(label_name)
    return test_images, test_labels


def load_chasedb1():
    test_images = []
    test_labels = []
    for file in glob.glob(os.path.join(args['test_path'], 'images', '*.jpg')):
        basename = os.path.basename(file)
        file_name = basename[:9]
        image_name = os.path.join(args['test_path'], 'images', basename)
        label_name = os.path.join(args['test_path'], 'ground_truth', file_name + '_1stHO.png')
        test_images.append(image_name)
        test_labels.append(label_name)
    return test_images, test_labels

def load_stare():
    test_images = []
    test_labels = []
    for file in glob.glob(os.path.join(args['test_path'], 'images', '*.ppm')):
        basename = os.path.basename(file)
        file_name = basename[:-4]
        image_name = os.path.join(args['test_path'], 'images', basename)
        label_name = os.path.join(args['test_path'], 'labels-ah', file_name + '.ah.ppm')
        test_images.append(image_name)
        test_labels.append(label_name)
    return test_images, test_labels


def load_padova1():
    test_images = []
    test_labels = []
    for file in glob.glob(os.path.join(args['test_path'], 'images', '*.tif')):
        basename = os.path.basename(file)
        file_name = basename[:-4]
        image_name = os.path.join(args['test_path'], 'images', basename)
        label_name = os.path.join(args['test_path'], 'label2', file_name + '_centerline_overlay.tif')
        test_images.append(image_name)
        test_labels.append(label_name)
    return test_images, test_labels


def load_octa():
    test_images = []
    test_labels = []
    for file in glob.glob(os.path.join(args['test_path'], 'images', '*.png')):
        basename = os.path.basename(file)
        file_name = basename[:-4]
        image_name = os.path.join(args['test_path'], 'images', basename)
        label_name = os.path.join(args['test_path'], 'label', file_name + '_nerve_ann.tif')
        test_images.append(image_name)
        test_labels.append(label_name)
    return test_images, test_labels


def load_net():
    # torch.serialization.add_safe_globals([DataParallel])
    # net = torch.load('/root/checkpoint/0719/drive/att12/CS_Net_DRIVE_1500_4_136.pkl',map_location='cuda',weights_only=False)
    # net = torch.load('/root/checkpoint/0719/drive/att23/CS_Net_DRIVE_1500_4_98.pkl',map_location='cuda',weights_only=False) 
    # net = torch.load('/root/checkpoint/0719/drive/attention/CS_Net_DRIVE_1500_4_78.pkl',map_location='cuda',weights_only=False)
    # net = torch.load('/root/checkpoint/0719/drive/bone/CS_Net_DRIVE_1500_4_108.pkl',map_location='cuda',weights_only=False)
    # net = torch.load('/root/checkpoint/0719/drive/rms/CS_Net_DRIVE_1500_4_97.pkl',map_location='cuda',weights_only=False)
    
    # net = torch.load('/root/checkpoint/0719/drive/rms13711/CS_Net_DRIVE_1500_4_144.pkl',map_location='cuda',weights_only=False)

    net = torch.load('/root/checkpoint/0719/drive/rms35711/CS_Net_DRIVE_1500_4_124.pkl',map_location='cuda',weights_only=False)
    

    return net


def save_prediction(pred, filename=''):
    save_path = args['pred_path'] + 'pred/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
        print("Make dirs success!")
    mask = pred.data.cpu().numpy() * 255
    mask = np.transpose(np.squeeze(mask, axis=0), [1, 2, 0])
    mask = np.squeeze(mask, axis=-1)
    # misc.imsave(save_path + filename + '.png', mask)
    # 转换为 uint8 格式
    mask = mask.astype(np.uint8)

    # 使用 Pillow 保存图像
    img = Image.fromarray(mask)
    img.save(save_path + filename + '.png')

def predict():
    net = load_net()
    # images, labels = load_nerve()
    images, labels = load_drive()
    # images, labels = load_stare()
    # images, labels = load_chasedb1()
    # images, labels = load_padova1()
    # images, labels = load_octa()

    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    Acc, Sen ,Sp ,F1= [], [], [], []

    with torch.no_grad():
        net.eval()
        for i in range(len(images)):
            print(images[i])
            name_list = images[i].split('/')
            index = name_list[-1][:-4]
            image = Image.open(images[i])
            image=image.convert("RGB")
            image = image.resize((args['img_size'],args['img_size']))
            image = transform(image).cuda()
            image = image.unsqueeze(0)
            
            label = Image.open(labels[i])
            # label=label.convert("RGB")
            label = label.resize((args['img_size'],args['img_size']))
            label = transform(label).cuda()
            label = label.unsqueeze(0)

            
            output = net(image)


            acc, sen, tt, sp, f1 = metrics(output, label, output.shape[0])
            print(f"acc: {round(acc,4)}, sen: {round(sen,4)}, tt: {tt}, sp: {round(sp,4)}, f1: {round(f1,4)}")
            
            save_prediction(output, filename=index + '_pred')
            # print("output saving successfully")
            Acc.append(acc)
            Sen.append(sen)
            Sp.append(sp)
            F1.append(f1)
        
        # print("Average acc:{1:.4f}, average sen:{2:.4f},average sp:{3:.4f},average f1:{4:.4f}".format(Acc, Sen, Sp, F1))
        print("Average acc:{0:.4f}, average sen:{1:.4f}, "
            "average sp:{2:.4f}, average f1:{3:.4f}".format(
            sum(Acc)/len(Acc), 
            sum(Sen)/len(Sen),
            sum(Sp)/len(Sp),
            sum(F1)/len(F1)))


if __name__ == '__main__':
    predict()
    thresh_OTSU(args['pred_path'] + 'pred/')
