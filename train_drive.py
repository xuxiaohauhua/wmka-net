"""
Training script for CS-Net
"""
import os
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
import visdom
import numpy as np
from model.wmka_model import build_unet
from dataloader.drive import Data
from utils.train_metrics_4 import metrics
from utils.visualize import init_visdom_line, update_lines
from utils.dice_loss_single_class import dice_coeff_loss

from datetime import datetime

# os.environ["CUDA_VISIBLE_DEVICES"] = "1"


args = {
    'root'      : '',
    'data_path' : '/root/assets/DRIVE-20250628',
    'epochs'    : 600,
    'lr'        : 0.0001, #0.0001
    'snapshot'  : 100,
    'test_step' : 1,
    'ckpt_path' : '/root/checkpoint/0711/drive/',
    'batch_size': 4,
}

# # # Visdom---------------------------------------------------------
# X, Y = 0, 0.5  # for visdom
# x_acc, y_acc = 0, 0
# x_sen, y_sen = 0, 0
# env, panel = init_visdom_line(X, Y, title='Train Loss', xlabel="iters", ylabel="loss")
# env1, panel1 = init_visdom_line(x_acc, y_acc, title="Accuracy", xlabel="iters", ylabel="accuracy")
# env2, panel2 = init_visdom_line(x_sen, y_sen, title="Sensitivity", xlabel="iters", ylabel="sensitivity")
# # ---------------------------------------------------------------

def save_ckpt(net, iter):
    if not os.path.exists(args['ckpt_path']):
        os.makedirs(args['ckpt_path'])
    torch.save(net, args['ckpt_path'] + 'CS_Net_DRIVE_1500_4_' + str(iter) + '.pkl')
    print('--->saved model:{}<--- '.format(args['root'] + args['ckpt_path']))

def delete_ckpt(iter):
    file_path = os.path.join('/root/checkpoint/0310/1500/', 'CS_Net_CHASE_0001_4_' + str(iter) + '.pkl')
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f'--->deleted model: {file_path}<---')
    else:
        print(f'File not found: {file_path}')

# adjust learning rate (poly)
def adjust_lr(optimizer, base_lr, iter, max_iter, power=0.9):
    lr = base_lr * (1 - float(iter) / max_iter) ** power
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def train():
    # set the channels to 3 when the format is RGB, otherwise 1.
    # net = CSNet(classes=1, channels=3).cuda()
    net = build_unet().cuda()
    # net = nn.DataParallel(net, device_ids=[0, 1]).cuda()
    optimizer = optim.Adam(net.parameters(), lr=args['lr'], weight_decay=0.0005)
    #critrion = nn.MSELoss().cuda()
    # critrion = nn.CrossEntropyLoss().cuda()
    #critrion = nn.BCELoss().cuda()
    critrion = nn.BCEWithLogitsLoss().cuda()
    # 获取当前时间并格式化为字符串
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    print('--- start training ---- [{0}] '.format(current_time))

    # load train dataset
    train_data = Data(args['data_path'], train=True)
    batchs_data = DataLoader(train_data, batch_size=args['batch_size'], num_workers=0, shuffle=True)

    iters = 1
    accuracy = 0.
    sensitivty = 0.
    iter_del = 0

    for epoch in range(args['epochs']):
        net.train()
        for idx, batch in enumerate(batchs_data):
            image = batch[0].cuda()
            label = batch[1].cuda()
            optimizer.zero_grad()
            pred = net(image)
            # pred = pred.squeeze_(1)
            loss = critrion(pred, label)
            # loss1 = critrion(pred, label)
            # loss2 = dice_coeff_loss(pred, label)
            # loss = loss1 + loss2
            loss.backward()
            optimizer.step()
            acc, sen, t, sp, f1 = metrics(pred, label, pred.shape[0])
            
            # print('[{0:d}:{1:d}] --- loss:{2:.10f}\tacc:{3:.4f}\tsen:{4:.4f}\tt:{5:.4f}'.format(epoch + 1,
            #                                                                          iters, loss.item(),
            #                                                                          acc / pred.shape[0],
            #                                                                          sen / pred.shape[0],
            #                                                                          t))
            print('[{0:d}:{1:d}] --- loss:{2:.10f}\tacc:{3:.4f}\tsen:{4:.4f}\tt:{5:.4f}\tsp:{6:.4f}\tf1:{7:.4f}'.format(epoch + 1, iters, loss.item(), acc / pred.shape[0], sen / pred.shape[0], t, sp/ pred.shape[0], f1/ pred.shape[0]))
            iters += 1
            # # ---------------------------------- visdom --------------------------------------------------
            # X, x_acc, x_sen = iters, iters, iters
            # Y, y_acc, y_sen = loss.item(), acc / pred.shape[0], sen / pred.shape[0]
            # update_lines(env, panel, X, Y)
            # update_lines(env1, panel1, x_acc, y_acc)
            # update_lines(env2, panel2, x_sen, y_sen)
            # --------------------------------------------------------------------------------------------

        # adjust_lr(optimizer, base_lr=args['lr'], iter=epoch, max_iter=args['epochs'], power=0.9)
        # if (epoch + 1) % args['snapshot'] == 0:
        #     save_ckpt(net, epoch + 1)

        # model eval
        if (epoch + 1) % args['test_step'] == 0:
            test_acc, test_sen,test_los,test_sp,test_f1= model_eval(net)
            print("Average loss:{0:.4f}, Average acc:{1:.4f}, average sen:{2:.4f},average sp:{3:.4f},average f1:{4:.4f}".format(test_los,test_acc, test_sen, test_sp, test_f1, t))

            # if (test_acc > 0.98) and ( test_sen > 0.86):
            # # if (test_acc > 0.97) :
            #     if (test_acc  > accuracy) & (test_sen  > sensitivty):

            #         # delete_ckpt(iter) #先删除上次最大的
            #         save_ckpt(net, epoch)  #直接覆盖保存的最新文件
            #         accuracy = test_acc
            #         sensitivty = test_sen



            # if (accuracy > test_acc) & (sensitivty > test_sen):
            #     save_ckpt(net, epoch + 1 + 8888888)
            #     accuracy = test_acc
            #     sensitivty = test_sen

            # if (test_acc  > accuracy) & (test_sen  > sensitivty) and (test_acc > 0.97) and ( test_sen > 0.73):
            #     save_ckpt(net, epoch + 1 + 800000000)
            #     accuracy = test_acc
            #     sensitivty = test_sen
            #     if iter_del != 0 :
            #         delete_ckpt(iter_del)
            #     iter_del = epoch + 1 + 800000000

                


def model_eval(net):
    
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print('Start testing model... [{0}] '.format(current_time))
    
    test_data = Data(args['data_path'], train=False)
    batchs_data = DataLoader(test_data, batch_size=1)

    net.eval()
    Acc, Sen ,Sp ,F1= [], [], [], []
    Los = []
    file_num = 0
    # critrion = nn.MSELoss().cuda()
    critrion = nn.BCEWithLogitsLoss().cuda()
    for idx, batch in enumerate(batchs_data):
        
        image = batch[0].float().cuda()
        label = batch[1].float().cuda()
        pred_val = net(image)
        
        loss = critrion(pred_val, label)

        acc, sen, tt, sp, f1 = metrics(pred_val, label, pred_val.shape[0])
        #print("loss5",loss5)
        #print("\t---\t test acc:{0:.4f}    test sen:{1:.4f}".format(acc, sen))
        print("\t---\t test loss:{0:.4f}  test acc:{1:.4f}    test sen:{2:.4f}    test t:{3:.4f}    test sp:{4:.4f}    test f1:{5:.4f}".format(loss.item(),acc, sen, tt, sp, f1))
        
        Acc.append(acc)
        Sen.append(sen)
        Los.append(loss.item())
        Sp.append(sp)
        F1.append(f1)
        file_num += 1
        # for better view, add testing visdom here.
    return np.mean(Acc), np.mean(Sen), np.mean(Los), np.mean(Sp), np.mean(F1)


if __name__ == '__main__':
    train()
