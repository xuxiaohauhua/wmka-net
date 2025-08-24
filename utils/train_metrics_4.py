import numpy as np
import os
import torch.nn as nn
import torch
from PIL import ImageOps, Image
from sklearn.metrics import confusion_matrix
from skimage import filters

from utils.evaluation_metrics3D import metrics_3d, Dice


def threshold(image):
    t = filters.threshold_otsu(image, nbins=256)
    image[image >= t] = 255
    image[image < t] = 0

    return image,t

def threshold_t(image):
    #t = filters.threshold_otsu(image, nbins=256)
    #t = filters.threshold_triangle(image)
    image[image >= 126] = 255
    image[image < 126] = 0
    #print('t= ',t)
    t = 126
    return image,t

def numeric_score(pred, gt):
    FP = np.float64(np.sum((pred == 255) & (gt == 0)))
    FN = np.float64(np.sum((pred == 0) & (gt == 255)))
    TP = np.float64(np.sum((pred == 255) & (gt == 255)))
    TN = np.float64(np.sum((pred == 0) & (gt == 0)))
    return FP, FN, TP, TN


def metrics(pred, label, batch_size):
    # pred = torch.argmax(pred, dim=1) # for CE Loss series
    outputs = (pred.data.cpu().numpy() * 255).astype(np.uint8)
    labels = (label.data.cpu().numpy() * 255).astype(np.uint8)
    outputs = outputs.squeeze(1)  # for MSELoss()
    labels = labels.squeeze(1)  # for MSELoss()
    outputs,t = threshold(outputs)  # for MSELoss()

    Acc, SEn ,Sp ,F1= 0., 0., 0.,0.
    for i in range(batch_size):
        img = outputs[i, :, :]
        gt = labels[i, :, :]
        acc, sen, sp, f1= get_acc(img, gt)
        Acc += acc
        SEn += sen
        Sp +=sp
        F1 +=f1
    return Acc, SEn, t, Sp, F1


# def metrics3dmse(pred, label, batch_size):
#     outputs = (pred.data.cpu().numpy() * 255).astype(np.uint8)
#     labels = (label.data.cpu().numpy() * 255).astype(np.uint8)
#     outputs = outputs.squeeze(1)  # for MSELoss()
#     labels = labels.squeeze(1)  # for MSELoss()
#     outputs = threshold(outputs)  # for MSELoss()

#     tp, fn, fp, IoU = 0, 0, 0, 0
#     for i in range(batch_size):
#         img = outputs[i, :, :, :]
#         gt = labels[i, :, :, :]
#         tpr, fnr, fpr, iou = metrics_3d(img, gt)
#         # dcr = Dice(img, gt)
#         tp += tpr
#         fn += fnr
#         fp += fpr
#         IoU += iou
#     return tp, fn, fp, IoU


# def metrics3d(pred, label, batch_size):
#     pred = torch.argmax(pred, dim=1)  # for CE loss series
#     outputs = (pred.data.cpu().numpy() * 255).astype(np.uint8)
#     labels = (label.data.cpu().numpy() * 255).astype(np.uint8)
#     # outputs = outputs.squeeze(1)  # for MSELoss()
#     # labels = labels.squeeze(1)  # for MSELoss()
#     # outputs = threshold(outputs)  # for MSELoss()

#     tp, fn, fp, IoU = 0, 0, 0, 0
#     for i in range(batch_size):
#         img = outputs[i, :, :, :]
#         gt = labels[i, :, :, :]
#         tpr, fnr, fpr, iou = metrics_3d(img, gt)
#         # dcr = Dice(img, gt)
#         tp += tpr
#         fn += fnr
#         fp += fpr
#         IoU += iou
#     return tp, fn, fp, IoU


def get_acc(image, label):
    #image = threshold(image)  gcc调用的时候，就已经起作用了

    FP, FN, TP, TN = numeric_score(image, label)
    acc = (TP + TN) / (TP + FN + TN + FP + 1e-10)
    sen = (TP) / (TP + FN + 1e-10)
    sp=(TN) / (TN + FP + 1e-10)
    f1 = 2*TP / (2*TP+FP+FN+ 1e-10)
    
    return acc, sen, sp, f1
