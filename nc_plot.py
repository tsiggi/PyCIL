import os
import pickle
import argparse

import numpy as np
import matplotlib.pyplot as plt

HARD_DRIVE_PATH = '/media/external/ctsiggiropoulos' 
check_average_accuracies = True
ONLY_FOR_NEW_TASKS = False
prefix = 'new_' if ONLY_FOR_NEW_TASKS else ''
title_sufix = ' [on the new classes of that task]'
INFO_FILE_NAME = prefix+'info.pkl'

models = ['lwf', 'foster' , 'der', 'tagfex']
# gamma = [0, 0.05, 0.1, 0.2, 0.5]
# kd_gamma = [0, 0.05, 0.1, 0.2, 0.5]
gamma = [0, 0.05, 0.1, 0.2, 0.5, 1, 2]
kd_gamma = [None, 0, 0.05, 0.1, 0.2, 0.5]
mcls_gamma = [None, 0.01, 0.05, 0.1, 0.5, 1]
mcls_flag = False
prefix += 'mcls_' if mcls_flag else ''
seed = [0, 1, 2]
colors = ['#1f77b4' , "#ff7f0e" , "#2ca02c" ,'#d62728' , "#9467bd" , "#8c564b"]
# colors = ["r", "g", "b", "c", "m", "y"]   # # red, green, blue, cyan, magenta, yellow
markers = ["o", "s", "v", "^", "D", "x"]  # circle, square, down-triangle, up-triangle, diamond, "x" 

datasets = ['mnist', 'cifar10', 'cifar100', 'cifar100_aa', 'imagenet100']

# ------------------------ plot for figure 3 mnist ---------------------------------------------------------------------
# id = 0
# PATH_TO_INFO = os.path.join(os.getcwd(), 'model_weights/') + datasets[id] + '/'
# PATH_TO_INFO_SGD = os.path.join(PATH_TO_INFO, 'SGD_info_new.pkl')
# PATH_TO_INFO_ADAM = os.path.join(PATH_TO_INFO, 'Adam_info_new.pkl')
# PATH_TO_INFO_LBFGS = os.path.join(PATH_TO_INFO, 'LBFGS_info_new.pkl')
#
# out_path = os.path.join(os.path.dirname(PATH_TO_INFO), 'imgs/')
# if not os.path.exists(out_path):
#     os.makedirs(out_path, exist_ok=True)
#
# with open(PATH_TO_INFO_SGD, 'rb') as f:
#     info_sgd = pickle.load(f)
#
# with open(PATH_TO_INFO_ADAM, 'rb') as f:
#     info_adam = pickle.load(f)
#
# with open(PATH_TO_INFO_LBFGS, 'rb') as f:
#     info_lbfgs = pickle.load(f)

# ------------------------ plot for figure 3 cifar 10 ------------------------------------------------------------------
# id = 1
# PATH_TO_INFO = os.path.join(os.getcwd(), 'model_weights/') + datasets[id] + '/'
# PATH_TO_INFO_SGD = os.path.join(PATH_TO_INFO, 'SGD_info_new.pkl')
# PATH_TO_INFO_ADAM = os.path.join(PATH_TO_INFO, 'Adam_info_new.pkl')
# PATH_TO_INFO_LBFGS = os.path.join(PATH_TO_INFO, 'LBFGS_info_new.pkl')
#
# out_path = os.path.join(os.path.dirname(PATH_TO_INFO), 'imgs/')
# if not os.path.exists(out_path):
#     os.makedirs(out_path, exist_ok=True)
#
# with open(PATH_TO_INFO_SGD, 'rb') as f:
#     info_sgd = pickle.load(f)
#
# with open(PATH_TO_INFO_ADAM, 'rb') as f:
#     info_adam = pickle.load(f)
#
# with open(PATH_TO_INFO_LBFGS, 'rb') as f:
#     info_lbfgs = pickle.load(f)

# ------------------------ plot for figure 6 mnist ---------------------------------------------------------------------
# id = 0
# PATH_TO_INFO = os.path.join(os.getcwd(), 'model_weights/') + datasets[id] + '_sota/'
# PATH_TO_INFO_ETFfc_false_fixdim_false = os.path.join(PATH_TO_INFO, 'ETFfc_'+'false_'+'fixdim_'+'false_'+'info_new.pkl')
# PATH_TO_INFO_ETFfc_true_fixdim_false = os.path.join(PATH_TO_INFO, 'ETFfc_'+'true_'+'fixdim_'+'false_'+'info_new.pkl')
# PATH_TO_INFO_ETFfc_false_fixdim_true = os.path.join(PATH_TO_INFO, 'ETFfc_'+'false_'+'fixdim_'+'true_'+'info_new.pkl')
# PATH_TO_INFO_ETFfc_true_fixdim_true = os.path.join(PATH_TO_INFO, 'ETFfc_'+'true_'+'fixdim_'+'true_'+'info_new.pkl')
#
# out_path = os.path.join(os.path.dirname(PATH_TO_INFO), 'imgs/')
# if not os.path.exists(out_path):
#     os.makedirs(out_path, exist_ok=True)
#
# with open(PATH_TO_INFO_ETFfc_false_fixdim_false, 'rb') as f:
#     info_ETFfc_false_fixdim_false = pickle.load(f)
#
# with open(PATH_TO_INFO_ETFfc_true_fixdim_false, 'rb') as f:
#     info_ETFfc_true_fixdim_false = pickle.load(f)
#
# with open(PATH_TO_INFO_ETFfc_false_fixdim_true, 'rb') as f:
#     info_ETFfc_false_fixdim_true = pickle.load(f)
#
# with open(PATH_TO_INFO_ETFfc_true_fixdim_true, 'rb') as f:
#     info_ETFfc_true_fixdim_true = pickle.load(f)

# ------------------------ plot for figure 6 cifar 10 ------------------------------------------------------------------
id = 3
m_id = 3
# PATH_TO_INFO = os.path.join(os.getcwd(), 'model_weights/') + datasets[id] + '_sota/'
PATH_TO_INFO = os.path.join(HARD_DRIVE_PATH, f'checkpoints/{models[m_id]}/{datasets[id]}_init=0_incr=10/') 

paths = []
for g in gamma:
    if mcls_flag : 
        for mcls in mcls_gamma: 
            p = os.path.join(PATH_TO_INFO,f"gamma={str(g).replace('.','_')}_mcls_gamma={str(mcls).replace('.','_')}_seed=")
            seed_list = []
            for s in seed:
                _p = p + f'{s}/{INFO_FILE_NAME}'
                if os.path.exists(_p) :
                    seed_list.append(s)
            if len(seed_list) > 0 : 
                paths.append({'path':p, 'seeds':seed_list, 'g':mcls if mcls is not None else 0, 'kg':None, 'mcls': mcls})

    else : 
        for kg in kd_gamma:
            p = os.path.join(PATH_TO_INFO,f"gamma={str(g).replace('.','_')}_kd_gamma={str(kg).replace('.','_')}_seed=")
            seed_list = []
            for s in seed:
                _p = p + f'{s}/{INFO_FILE_NAME}'
                if os.path.exists(_p) :
                    seed_list.append(s)
            if len(seed_list) > 0 : 
                paths.append({'path':p, 'seeds':seed_list, 'g':g, 'kg':kg, 'mcls': None })

print(paths)

# LOAD INFO DATA
for i, path in enumerate(paths): 
    model_data = []
    for s in path['seeds']: 
        with open(path['path']+f"{s}/{INFO_FILE_NAME}", 'rb') as f:
            model_data.append(pickle.load(f))
    paths[i]['data'] = model_data


# XTICKS = [0, 50, 100, 150, 200]

def plot_collapse(test=False):
    fig = plt.figure(figsize=(10, 8))
    test_sufix = '_test' if test else '' 
    test_prefix = 'test_' if test else '' 

    for j, path in enumerate(paths): 
        plt.clf()

        for i, info in enumerate(path['data']):
            plt.plot(np.arange(1, 10.1), info['collapse_metric'+test_sufix], color= colors[i%6], label=f"seed={path['seeds'][i]}", marker=markers[i%6], ms=16, markevery=1, linewidth=5, alpha=0.7)

        plt.xlabel('Tasks', fontsize=40)
        plt.ylabel(r'$\mathcal{NC}_1$', fontsize=40)
        plt.xticks(np.arange(1, 10.1), fontsize=30)
        plt.title('Collapse_metric{} on {}'.format(test_sufix, paths[j]['path'][33:-6].replace('/',' ').replace('_',' ')+ title_sufix))
        plt.legend(fontsize=20)
        plt.grid(True)
        
        if not os.path.exists(path['path'][:-6]):
            os.makedirs(path['path'][:-6])
        fig.savefig(path['path'][:-6]+ f"/{prefix}{test_prefix}NC1.png", bbox_inches='tight')
        # print(">>> [INFO] [plot_collapse()] saved on: " + path['path'][:-6] + "/NC1.png")
    plt.close()

    # plt.plot(info_ETFfc_false_fixdim_false['collapse_metric'], 'c', marker='v', ms=16, markevery=15, linewidth=5, alpha=0.7)
    # plt.plot(info_ETFfc_true_fixdim_false['collapse_metric'], 'b', marker='o', ms=16, markevery=15, linewidth=5, alpha=0.7)
    # plt.plot(info_ETFfc_false_fixdim_true['collapse_metric'], 'g', marker='s', ms=16, markevery=15, linewidth=5, alpha=0.7)
    # plt.plot(info_ETFfc_true_fixdim_true['collapse_metric'], 'r', marker='X', ms=16, markevery=15, linewidth=5, alpha=0.7)

    # plt.xlabel('Epoch', fontsize=40)
    # plt.ylabel(r'$\mathcal{NC}_1$', fontsize=40)
    # plt.xticks(XTICKS, fontsize=30)

    # plt.yticks(np.arange(-0.1, 0.41, 0.1), fontsize=30) # plot for figure 3 mnist
    # plt.yticks(np.arange(-2, 6.01, 2), fontsize=30) # plot for figure 3 cifar10
    # plt.yticks(np.arange(-0.1, 0.21, 0.1), fontsize=30) # plot for figure 6 mnist
    # plt.yticks(np.arange(0, 12.1, 4), fontsize=30) # plot for figure 6 cifar 10

    # plt.legend(['SGD', 'Adam', 'LBFGS'], fontsize=30, loc=4) # plot for figure 3
    # plt.legend(['learned classifier, d=512', 'fixed classifier, d=512', 'learned classifier, d=10', 'fixed classifier, d=10'], fontsize=30, loc=4) # plot for figure 6 mnist-restnet18, cifar10-resnet18
    # plt.legend(['learned classifier, d=2048', 'fixed classifier, d=2048', 'learned classifier, d=10', 'fixed classifier, d=10'], fontsize=30)  # plot for figure 6 cifar10-resnet50

    # plt.axis([0, 200, -0.01, 0.4]) # plot for figure 3 mnist
    # plt.axis([0, 200, -0.2, 6]) # plot for figure 3 cifar10
    # plt.axis([0, 200, -0.01, 0.2]) # plot for figure 6 mnist
    # plt.axis([0, 200, -0.4, 12]) # plot for figure 6 cifar 10

    # fig.savefig(out_path + datasets[id] + "-resnet18-NC1.pdf", bbox_inches='tight')


def plot_ETF():
    fig = plt.figure(figsize=(10, 8))

    for j, path in enumerate(paths): 
        plt.clf()
        for i, info in enumerate(path['data']):
            plt.plot(np.arange(1, 10.1), info['ETF_metric'], color= colors[i%6], label=f"seed={path['seeds'][i]}", marker=markers[i%6], ms=16, markevery=1, linewidth=5, alpha=0.7)

        plt.title('ETF_metric on {}'.format(path['path'][33:-6].replace('/',' ').replace('_',' ') + title_sufix))
        plt.xlabel('Tasks', fontsize=40)
        plt.ylabel(r'$\mathcal{NC}_2$', fontsize=40)
        plt.xticks(np.arange(1, 10.1), fontsize=30)
        plt.legend(fontsize=20)
        plt.grid(True)

        fig.savefig(path['path'][:-6]+ f"/{prefix}NC2.png", bbox_inches='tight')
        # print(">>> [INFO] [plot_ETF()] saved on : " + path['path'][:-6] + "/NC2.png")
    plt.close()


def plot_WH_relation(test=False):
    fig = plt.figure(figsize=(10, 8))
    test_sufix = '_test' if test else '' 
    test_prefix = 'test_' if test else '' 
    
    for j, path in enumerate(paths): 
        plt.clf()

        for i, info in enumerate(path['data']):
            plt.plot(np.arange(1, 10.1), info['WH_relation_metric'+test_sufix], color= colors[i%6], label=f"seed={path['seeds'][i]}", marker=markers[i%6], ms=16, markevery=1, linewidth=5, alpha=0.7)

        plt.title('WH_relation_metric{} on {}'.format(test_sufix, path['path'][33:-6].replace('/',' ').replace('_',' ')+ title_sufix))
        plt.xlabel('Tasks', fontsize=40)
        plt.ylabel(r'$\mathcal{NC}_3$', fontsize=40)
        plt.xticks(np.arange(1, 10.1), fontsize=30)
        plt.legend(fontsize=20)
        plt.grid(True)

        fig.savefig(path['path'][:-6]+ f"/{prefix}{test_prefix}NC3.png", bbox_inches='tight')
        # print(">>> [INFO] [plot_WH_relation()] saved on : " + path['path'][:-6] + "/NC3.png")
    plt.close()


def plot_residual(test=False):
    fig = plt.figure(figsize=(10, 8))
    test_sufix = '_test' if test else '' 
    test_prefix = 'test_' if test else '' 

    for j, path in enumerate(paths): 
        plt.clf()

        for i, info in enumerate(path['data']):
            plt.plot(np.arange(1, 10.1), info['Wh_b_relation_metric'+test_sufix], color= colors[i%6], label=f"seed={path['seeds'][i]}", marker=markers[i%6], ms=16, markevery=1, linewidth=5, alpha=0.7)

        plt.title('Wh_b_relation_metric{} on {}'.format(test_sufix, path['path'][33:-6].replace('/',' ').replace('_',' ')+ title_sufix))
        plt.xlabel('Tasks', fontsize=40)
        plt.ylabel(r'$\mathcal{NC}_4$', fontsize=40)
        plt.xticks(np.arange(1, 10.1), fontsize=30)
        plt.legend(fontsize=20)
        plt.grid(True)

        fig.savefig(path['path'][:-6]+ f"/{prefix}{test_prefix}NC4.png", bbox_inches='tight')
        # print(">>> [INFO] [plot_WH_relation()] saved on : " + path['path'][:-6] + "/NC3.png")
    plt.close()
    

def plot_train_test_acc(print_std=False):
    fig = plt.figure(figsize=(35, 22))

    plt.clf()
    for j, path in enumerate(paths): 

        av_train = np.array([path['data'][i]['train_acc1'] for i in range(len(path['data']))])
        av_incr = np.mean(av_train, axis=0)
        std_incr = np.std(av_train, axis=0)

        av_test = np.array([path['data'][i]['test_acc1'] for i in range(len(path['data']))])
        av_test_incr = np.mean(av_test, axis=0)
        std_test_incr = np.std(av_test, axis=0)

        if print_std : 
            plt.errorbar(np.arange(1, 10.1), av_incr, yerr=std_incr, fmt='-' , color= colors[j%6], label=f"g:{path['g']}", capsize=10+j, marker=markers[j%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
            plt.errorbar(np.arange(1, 10.1), av_test_incr, yerr=std_test_incr, fmt='-' , color= colors[j%6], label=f"test g:{path['g']}", capsize=10+j, marker=markers[j%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
        else : 
            plt.plot(np.arange(1, 10.1), av_incr, color= colors[j%6], label=f"train g:{path['g']}", marker=markers[j%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
            plt.plot(np.arange(1, 10.1), av_test_incr, color= colors[j%6], label=f"test g:{path['g']}", marker=markers[(j+1)%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
        # print(path)
        # print(f"For g: {path['g']}, top-1 Last acc (train : {av_incr[-1]}, test : {av_test_incr[-1]})")
        print("For g: %s, top-1 Last acc (test : %.2f)" % (path['g'], av_test_incr[-1]))
        # print("For g: %s mcls: %s, top-1 Last acc (test : %.2f)" % (path['g'], path['mcls'], av_test_incr[-1]))
    else : 

        plt.title('Train & Test accuracy on {}'.format(PATH_TO_INFO.replace('/',' ').replace('_',' ')+ title_sufix), fontsize=30)
        plt.xlabel('Tasks', fontsize=40)
        plt.ylabel('Accuracy', fontsize=40)
        plt.xticks(np.arange(1, 10.1), fontsize=30)
        plt.yticks(fontsize=30)
        plt.legend(fontsize=20)
        plt.grid(True)

        fig.savefig(PATH_TO_INFO+ f"{prefix}train-test-acc.png", bbox_inches='tight')
        # print(">>> [INFO] [plot_train_acc()] saved on : " + path['path'][:-6] + "/NC3.png")
    plt.close()


def plot_train_acc():
    fig = plt.figure(figsize=(10, 8))

    for j, path in enumerate(paths): 
        plt.clf()

        for i, info in enumerate(path['data']):
            plt.plot(np.arange(1, 10.1), info['train_acc1'], color= colors[i%6],label=f"seed={path['seeds'][i]}", marker=markers[i%6], ms=16, markevery=1, linewidth=5, alpha=0.7)

        plt.title('Train accuracy on {}'.format(path['path'][33:-6].replace('/',' ').replace('_',' ')+ title_sufix))
        plt.xlabel('Tasks', fontsize=40)
        plt.ylabel('Train accuracy', fontsize=40)
        plt.xticks(np.arange(1, 10.1), fontsize=30)
        plt.legend(fontsize=20)
        plt.grid(True)

        fig.savefig(path['path'][:-6]+ f"/{prefix}train-acc.png", bbox_inches='tight')
        # print(">>> [INFO] [plot_train_acc()] saved on : " + path['path'][:-6] + "/NC3.png")
    plt.close()

def plot_test_acc():
    fig = plt.figure(figsize=(10, 8))

    for j, path in enumerate(paths): 
        plt.clf()

        for i, info in enumerate(path['data']):
            plt.plot(np.arange(1, 10.1), info['test_acc1'], color= colors[i%6], label=f"seed={path['seeds'][i]}", marker=markers[i%6], ms=16, markevery=1, linewidth=5, alpha=0.7)

        plt.title('Test accuracy on {}'.format(path['path'][33:-6].replace('/',' ').replace('_',' ')+ title_sufix))
        plt.xlabel('Tasks', fontsize=40)
        plt.ylabel('Test accuracy', fontsize=40)
        plt.xticks(np.arange(1, 10.1), fontsize=30)
        plt.legend(fontsize=20)
        plt.grid(True)

        fig.savefig(path['path'][:-6]+ f"/{prefix}test-acc.png", bbox_inches='tight')
       # print(">>> [INFO] [plot_test_acc()] saved on : " + PATHS_TO_INFO[i][:-8]+ "test-acc.png")
    plt.close()

def plot_sigmas(): 
    fig = plt.figure(figsize=(10, 8))

    for j, path in enumerate(paths): 
        plt.clf()

        for i, info in enumerate(path['data']):
            plt.plot(np.arange(1, 10.1), info['trace_sigma_w'], color= colors[4], label=f"tr(sigma_w), seed={path['seeds'][i]}", marker=markers[(2*i)%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
            plt.plot(np.arange(1, 10.1), info['trace_sigma_b'], color= colors[2], label=f"tr(sigma_b), seed={path['seeds'][i]}", marker=markers[(2*i+1)%6], ms=16, markevery=1, linewidth=5, alpha=0.7)

        plt.title("Trace's of Sigma's on {}".format(path['path'][33:-6].replace('/',' ').replace('_',' ')+ title_sufix))
        plt.xlabel('Tasks', fontsize=40)
        plt.ylabel('Traces of Sigma', fontsize=40)
        plt.xticks(np.arange(1, 10.1), fontsize=30)
        plt.figtext(0.5, -0.05, "High tr(s_w)-> NC1 incr & High tr(s_b) -> NC1 dec.", ha="center", fontsize=22)
        plt.legend(fontsize=20)
        plt.grid(True)

        fig.savefig(path['path'][:-6]+ f"/{prefix}sigma-traces.png", bbox_inches='tight')
       # print(">>> [INFO] [plot_test_acc()] saved on : " + PATHS_TO_INFO[i][:-8]+ "test-acc.png")
    plt.close()


# def plot_sigmas_ratio(): 
#     fig = plt.figure(figsize=(10, 8))

#     for j, path in enumerate(paths): 
#         plt.clf()

#         for i, info in enumerate(path['data']):
#             plt.plot(np.arange(1, 10.1), info['trace_sigma_w']/info['trace_sigma_b'], color= colors[(i+3)%6], label=f"tr(sigma_w)/tr(sigma_b), seed={path['seeds'][i]}", marker=markers[(2*i)%6], ms=16, markevery=1, linewidth=5, alpha=0.7)

#         plt.title(". {}".format(path['path'][33:-6].replace('/',' ').replace('_',' ')+ title_sufix))
#         plt.figtext(0.5, -0.05, "high tr(s_w)-> NC1 incr, high tr(s_b) -> NC1 dec.", ha="center", fontsize=12)
#         plt.xlabel('Tasks', fontsize=40)
#         plt.ylabel('Traces of Sigma', fontsize=40)
#         plt.xticks(np.arange(1, 10.1), fontsize=30)
#         plt.legend(fontsize=20)
#         plt.grid(True)

#         fig.savefig(path['path'][:-6]+ f"/{prefix}sigma-traces.png", bbox_inches='tight')
#        # print(">>> [INFO] [plot_test_acc()] saved on : " + PATHS_TO_INFO[i][:-8]+ "test-acc.png")
#     plt.close()


def plot_average_accuracy_improvements(train=True, print_std=False): 
    fig = plt.figure(figsize=(20, 15))
    base_test_acc = None
    subfix = '_train' if train else '_test'
    subfix += '_with_std' if print_std else ''
    cnt = 0 
    base_acc= None
    for j, path in enumerate(paths): 
        if path['g'] == 0 and (path['kg'] == 0 or path['kg'] is None): 
            if train : 
                base_acc = np.array([path['data'][i]['train_acc1'] for i in range(len(path['data']))]) 
            else : 
                base_acc = np.array([path['data'][i]['test_acc1'] for i in range(len(path['data']))])
    if base_acc is None : 
        return 

    for j, path in enumerate(paths):
        # if path['kg'] != 0 or (path['g'] == 0 and path['kg'] == 0):  
        if path['kg'] != None or (path['g'] == 0 and path['kg'] == None):  
            continue
        
        if train : 
            _dif_from_base = np.array([path['data'][i]['train_acc1'] for i in range(len(path['data']))]) - base_acc 
        else : 
            _dif_from_base = np.array([path['data'][i]['test_acc1'] for i in range(len(path['data']))]) - base_acc 
        av_incr = np.mean(_dif_from_base, axis=0)
        std_incr = np.std(_dif_from_base, axis=0)

        if print_std : 
            plt.errorbar(np.arange(1, 10.1), av_incr, yerr=std_incr, fmt='-' , color= colors[cnt%6], label=f"g:{path['g']}", capsize=10+j, marker=markers[cnt%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
        else : 
            plt.plot(np.arange(1, 10.1), av_incr, color= colors[cnt%6], label=f"g:{path['g']}", marker=markers[cnt%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
        cnt += 1


    plt.title("{} average {} accuracy improvements for different g values".format(models[m_id], '_train' if train else '_test'), fontsize=20)
    plt.xlabel('Tasks', fontsize=40)
    plt.ylabel('Accuracy (%)', fontsize=40)
    plt.xticks(np.arange(1, 10.1), fontsize=30)
    plt.yticks(fontsize=30)
    plt.legend(fontsize=20)
    plt.grid(True)

    fig.savefig(PATH_TO_INFO+ f"{prefix}average{'_train' if train else '_test'}_accuracies_improvements{'_with_std' if print_std else ''}.png", bbox_inches='tight')
    # print(">>> [INFO] [plot_test_acc()] saved on : " + PATHS_TO_INFO[i][:-8]+ "test-acc.png")
    plt.close()

def plot_nc_collapse_improvements(test=True, print_std=False): 
    fig = plt.figure(figsize=(20, 15))
    _t = '_test' if test else '' 
    subfix = '_with_std' if print_std else ''
    cnt = 0 
    base_nc1 = None
    for i, path in enumerate(paths): 
        if path['g'] == 0 and (path['kg'] == 0 or path['kg'] == None): 
            base_nc1 = np.array([path['data'][i]['collapse_metric'+_t] for i in range(len(path['data']))]) 
    
    if base_nc1 is None : 
        return 

    for i, path in enumerate(paths):
        if path['kg'] != None or (path['g'] == 0 and path['kg'] == None):  
            continue
        
        _dif_from_base = np.array([path['data'][i]['collapse_metric'+_t] for i in range(len(path['data']))]) - base_nc1

        nc1_av_incr = np.mean(_dif_from_base , axis=0)
        nc1_std_incr = np.std(_dif_from_base , axis=0)

        if print_std : 
            plt.errorbar(np.arange(1, 10.1), nc1_av_incr, yerr=nc1_std_incr, fmt='-' , color= colors[cnt%6], label=f"nc1 g:{path['g']}", capsize=10, marker=markers[cnt%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
        else : 
            plt.plot(np.arange(1, 10.1), nc1_av_incr, color= colors[cnt%6], label=f"nc1 g:{path['g']}", marker=markers[cnt%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
        cnt += 1

    plt.title("{} average NC1 {} improvements from base model (g=0) for different g values".format(models[m_id], _t[1:]))
    plt.xlabel('Tasks', fontsize=40)
    plt.ylabel(r'$\mathcal{NC}_1$ Imrpovements', fontsize=40)
    plt.xticks(np.arange(1, 10.1), fontsize=30)
    plt.yticks(fontsize=30)
    plt.legend(fontsize=20)
    plt.grid(True)
    fig.savefig(PATH_TO_INFO+ f"{prefix}NC1{_t}_improvements{subfix}.png", bbox_inches='tight')
    # print(">>> [INFO] [plot_test_acc()] saved on : " + PATHS_TO_INFO[i][:-8]+ "test-acc.png")
    plt.close()

def plot_all_collapse_metrics(test=True, print_std=False):
    fig = plt.figure(figsize=(20, 15))
    cnt = 0 
    _t = '_test' if test else '' 
    subfix = '_with_std' if print_std else ''

    for i, path in enumerate(paths):
        if path['kg'] is not None :  
            continue

        mean = np.mean([path['data'][i]['collapse_metric'+_t] for i in range(len(path['data']))], axis=0)
        std = np.std([path['data'][i]['collapse_metric'+_t] for i in range(len(path['data']))], axis=0)

        if print_std : 
            plt.errorbar(np.arange(1, 10.1), mean, yerr=std, fmt='-' , color= colors[cnt%6], label=f"nc1 g:{path['g']}", marker=markers[cnt%6], capsize=10, ms=16, markevery=1, linewidth=5, alpha=0.7)
        else : 
            plt.plot(np.arange(1, 10.1), mean, color= colors[cnt%6], label=f"nc1 g:{path['g']}", marker=markers[cnt%6], ms=16, markevery=1, linewidth=5, alpha=0.7)
        cnt += 1

    plt.title("{} average (dif seeds) NC1 {} metric for all different g values".format(models[m_id], _t[1:]), fontsize=20)
    plt.xlabel('Tasks', fontsize=40)
    plt.ylabel(r'$\mathcal{NC}_1$', fontsize=40)
    plt.xticks(np.arange(1, 10.1), fontsize=30)
    plt.yticks(fontsize=30)
    plt.legend(fontsize=20)
    plt.grid(True)
    fig.savefig(PATH_TO_INFO+ f"{prefix}NC1{_t}_for_all_models{subfix}.png", bbox_inches='tight')
    # print(">>> [INFO] [plot_test_acc()] saved on : " + PATHS_TO_INFO[i][:-8]+ "test-acc.png")
    plt.close()



def main():

    # plot_average_accuracies()

    plot_average_accuracy_improvements(train=True)
    plot_average_accuracy_improvements(train=False)
    plot_average_accuracy_improvements(train=True, print_std=True)
    plot_average_accuracy_improvements(train=False, print_std=True)
    plot_nc_collapse_improvements()
    plot_nc_collapse_improvements(test=False)
    plot_all_collapse_metrics(test=True)
    plot_all_collapse_metrics(test=False)

    # plot_collapse()
    # plot_ETF()
    # plot_WH_relation()
    # plot_residual()

    plot_train_test_acc()
    # plot_train_acc()
    # plot_test_acc()

    # plot_sigmas()  # Used to see the behaviour of s_w, s_b in nc1 metric
    

if __name__ == "__main__":
    main()
