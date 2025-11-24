import sys
import logging
import copy
import torch
from utils import factory
from utils.data_manager import DataManager
from utils.toolkit import count_parameters
import os
import numpy as np
import time
from torch.utils.tensorboard import SummaryWriter

HARD_DRIVE_PATH = '/media/external/ctsiggiropoulos/' 
T = ''

def train(args):
    seed_list = copy.deepcopy(args["seed"])
    gamma = args.get("gamma", None)
    gamma_list = copy.deepcopy(gamma) if gamma is not None else [None]
    device = copy.deepcopy(args["device"])
    kd_gamma = args.get("kd_gamma", None)
    kd_gamma_list =  copy.deepcopy(kd_gamma) if kd_gamma is not None else [None]
    mcls_gamma = args.get("mcls_gamma", None)
    mcls_gamma_list =  copy.deepcopy(mcls_gamma) if mcls_gamma is not None else [None]
    

    for kd_gamma in kd_gamma_list:
        args["kd_gamma"] = kd_gamma

        for mcls_gamma in mcls_gamma_list:
            args["mcls_gamma"] = mcls_gamma

            for gamma in gamma_list:
                args["gamma"] = gamma

                for seed in seed_list:
                    args["seed"] = seed
                    args["device"] = device
                    _train(args)


def _train(args):

    init_cls = 0 if args ["init_cls"] == args["increment"] else args["init_cls"]

    logs_name  = "logs/{}/{}_init={}_incr={}".format(args["model_name"] + T ,args["dataset"], init_cls, args['increment'])
    # logs_name += '/gamma=%s_mcls_gamma=%s_seed=%d/' % (str(args['gamma']).replace('.', "_"), str(args['mcls_gamma']).replace('.', "_"), args['seed'])
    logs_name += '/gamma=%s_seed=%d/' % (str(args['gamma']).replace('.', "_"), args['seed'])


    if not os.path.exists(logs_name):
        os.makedirs(logs_name)
    if not os.path.exists(HARD_DRIVE_PATH + 'checkpoints' + logs_name[4:]):
        os.makedirs(HARD_DRIVE_PATH + 'checkpoints' + logs_name[4:])

    logfilename = logs_name + 'logfile.log'
    
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] => %(message)s",
        handlers=[
            logging.FileHandler(filename=logfilename),
            logging.StreamHandler(sys.stdout),
        ],
    )

    _set_random()
    _set_device(args)
    print_args(args)
    data_manager = DataManager(
        args["dataset"],
        args["shuffle"],
        args["seed"],
        args["init_cls"],
        args["increment"],
        args["aug"] if "aug" in args else 1
    )
    model = factory.get_model(args["model_name"], args)

    cnn_curve, nme_curve = {"top1": [], "top5": []}, {"top1": [], "top5": []}
    cnn_curve2 = {"top1": [], "top5": []}
    cnn_matrix, nme_matrix = [], []

    f = f"runs/{args['model_name'] + T}/gamma_{str(args['gamma']).replace('.', '_')}seed=_{args['seed']}_{time.strftime('%Y%m%d_%H%M%S')}"
    if not os.path.exists(f):
        os.makedirs(f)
    writer = SummaryWriter(f)

    for task in range(data_manager.nb_tasks):
        if args.get("load_from_task", None) is not None : 
            model._total_classes = task*args['increment'] + args['init_cls']

            if task < args.get("load_from_task", -1):
                print(f">>> Skipping task {task} / {data_manager.nb_tasks - 1}")
                model._network.update_fc(model._total_classes)

            elif task == args.get("load_from_task", -1):
                print(f">>> Load model from task {task}")
                model._network.update_fc(model._total_classes)
                path = '/media/external/ctsiggiropoulos/checkpoints' + logs_name[4:] + 'model_on_task_{}.pkl'.format(task)
                print(path)
                if os.path.exists(path): 
                    checkpoint = torch.load(path)
                    model._network.load_state_dict(checkpoint['model_state_dict'])
                else:
                    print(f'[WARNING] >>> Stored model for task {task} not found in {path}.')
                    break

                model._network.to(model._device)
                model._construct_exemplar_unified(data_manager, args.get("memory_size") // model._total_classes)
                model.after_task()
                args["load_from_task"] = None
            else : 
                args["load_from_task"] = None
            
            continue

        logging.info("All params: {}".format(count_parameters(model._network)))
        logging.info(
            "Trainable params: {}".format(count_parameters(model._network, True))
        )
        model.incremental_train(data_manager, writer)
        cnn_accy, nme_accy = model.eval_task()
        model.after_task()

        model.save_checkpoint(HARD_DRIVE_PATH + 'checkpoints' + logs_name[4:] + "model_on_task")

        if nme_accy is not None:
            logging.info("CNN: {}".format(cnn_accy["grouped"]))
            logging.info("NME: {}".format(nme_accy["grouped"]))

            cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
            cnn_keys_sorted = sorted(cnn_keys)
            cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys_sorted]
            cnn_matrix.append(cnn_values)

            nme_keys = [key for key in nme_accy["grouped"].keys() if '-' in key]
            nme_keys_sorted = sorted(nme_keys)
            nme_values = [nme_accy["grouped"][key] for key in nme_keys_sorted]
            nme_matrix.append(nme_values)


            cnn_curve["top1"].append(cnn_accy["top1"])
            cnn_curve["top5"].append(cnn_accy["top5"])

            nme_curve["top1"].append(nme_accy["top1"])
            nme_curve["top5"].append(nme_accy["top5"])

            logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
            logging.info("CNN top5 curve: {}".format(cnn_curve["top5"]))
            logging.info("NME top1 curve: {}".format(nme_curve["top1"]))
            logging.info("NME top5 curve: {}\n".format(nme_curve["top5"]))

            print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
            print('Average Accuracy (NME):', sum(nme_curve["top1"])/len(nme_curve["top1"]))

            logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
            logging.info("Average Accuracy (NME): {}".format(sum(nme_curve["top1"])/len(nme_curve["top1"])))
        else:
            
            logging.info("CNN : {}".format(cnn_accy["grouped"]))

            cnn_curve["top1"].append(cnn_accy["top1"])  
            cnn_curve["top5"].append(cnn_accy["top5"])  

            if not model._dual_head :
                cnn_keys = [key for key in cnn_accy["grouped"].keys() if '-' in key]
                cnn_keys_sorted = sorted(cnn_keys)
                cnn_values = [cnn_accy["grouped"][key] for key in cnn_keys_sorted]
                cnn_matrix.append(cnn_values)

                logging.info("CNN top1 curve: {}".format(cnn_curve["top1"]))
                logging.info("CNN top5 curve: {}\n".format(cnn_curve["top5"]))

                print('Average Accuracy (CNN):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
                logging.info("Average Accuracy (CNN): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))

            else :
                cnn_curve2["top1"].append(cnn_accy2["top1"]) # OCCE head
                cnn_curve2["top5"].append(cnn_accy2["top5"]) # OCCE head

                logging.info("[HEAD #1] CNN top1 curve: {}".format(cnn_curve["top1"]))
                logging.info("[HEAD #2] CNN top1 curve: {}".format(cnn_curve2["top1"]))
                logging.info("[HEAD #1] CNN top5 curve: {}".format(cnn_curve["top5"]))
                logging.info("[HEAD #2] CNN top5 curve: {}\n".format(cnn_curve2["top5"]))

                print('Average Accuracy (CNN Head #1):', sum(cnn_curve["top1"])/len(cnn_curve["top1"]))
                print('Average Accuracy (CNN Head #2):', sum(cnn_curve2["top1"])/len(cnn_curve2["top1"]))
                logging.info("Average Accuracy (CNN Head #1): {}".format(sum(cnn_curve["top1"])/len(cnn_curve["top1"])))
                logging.info("Average Accuracy (CNN Head #2): {}".format(sum(cnn_curve2["top1"])/len(cnn_curve2["top1"])))

    #     break 
    # return    

    if len(cnn_matrix)>0:
        np_acctable = np.zeros([task + 1, task + 1])
        for idxx, line in enumerate(cnn_matrix):
            idxy = len(line)
            np_acctable[idxx, :idxy] = np.array(line)
        np_acctable = np_acctable.T
        forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
        print('Accuracy Matrix (CNN):')
        print(np_acctable)
        print('Forgetting (CNN):', forgetting)
        logging.info('Forgetting (CNN): {}'.format(forgetting))
    if len(nme_matrix)>0:
        np_acctable = np.zeros([task + 1, task + 1])
        for idxx, line in enumerate(nme_matrix):
            idxy = len(line)
            np_acctable[idxx, :idxy] = np.array(line)
        np_acctable = np_acctable.T
        forgetting = np.mean((np.max(np_acctable, axis=1) - np_acctable[:, task])[:task])
        print('Accuracy Matrix (NME):')
        print(np_acctable)
        print('Forgetting (NME):', forgetting)
        logging.info('Forgetting (NME): {}'.format(forgetting))


def _set_device(args):
    device_type = args["device"]
    gpus = []

    for device in device_type:
        if device == -1:
            device = torch.device("cpu")
        else:
            device = torch.device("cuda:{}".format(device))

        gpus.append(device)

    args["device"] = gpus


def _set_random():
    torch.manual_seed(1)
    torch.cuda.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info("{}: {}".format(key, value))
