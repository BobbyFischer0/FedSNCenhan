"""Run the FedSNC noisy-label federated learning experiment."""

import copy
import os
import random
import sys
import warnings
import math

try:
    import umap.umap_ as umap
except ImportError:
    print("Trying to install required module: umap\n")
    os.system('python -m pip install -q umap umap-learn')
import umap.umap_ as umap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import numpy as np
import torch
from torch.utils.data import Subset
from sklearn.mixture import GaussianMixture
import torch.nn as nn

from util.options import args_parser
from util.local_training import LocalUpdate, globaltest
from util.fedavg import FedAvg, noise_aware_aggregation
from util.util import add_noise, get_output, js_divergence, lid_term, nostdout
from util.dataset import get_dataset, get_proxy_datset
from util.visualize import visual_non_iid
from model.build_model import build_model

warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

np.set_printoptions(threshold=np.inf)

if __name__ == '__main__':
    # Parse experiment configuration and initialize deterministic seeds.
    args = args_parser()
    print('---------------------- Arguments ----------------------\n')
    for key, value in vars(args).items():
        print(f'\t{key}: {value}')
    print('\n-----------------------------------------------------\n')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.noise_type != 'mix':
        settings = f'{args.noise_type}_{args.dataset}_size_p_{args.size_p}_iid_sys_{args.level_n_system}_low_{args.level_n_lowerb}_upper_{args.level_n_upperb}' if args.iid \
            else f'{args.noise_type}_{args.dataset}_size_p_{args.size_p}_non_iid_p_{args.non_iid_prob_class}_dirich_{args.alpha_dirichlet}_sys_{args.level_n_system}_low_{args.level_n_lowerb}_upper_{args.level_n_upperb}'
    else:
        settings = f'{args.noise_type}_{args.dataset}_size_p_{args.size_p}_iid_mix_{args.level_system_mix}_sys_{args.level_n_system}_low_{args.level_n_lowerb}_upper_{args.level_n_upperb}' if args.iid \
            else f'{args.noise_type}_{args.dataset}_size_p_{args.size_p}_non_iid_p_{args.non_iid_prob_class}_dirich_{args.alpha_dirichlet}_mix_{args.level_system_mix}_sys_{args.level_n_system}_low_{args.level_n_lowerb}_upper_{args.level_n_upperb}'
    if args.no_term_2:
        settings = 'no_term_2_' + settings
    if args.no_term_1:
        settings = 'no_term_1_' + settings
    if not args.correction:
        settings = 'no_correction_' + settings
    if not args.fine_tuning:
        settings = 'no_fine_tuning_' + settings
    if not args.dynamic_confidence:
        settings = 'no_dynamic_confidence_' + settings
    settings = f'proxy_{args.proxy_dataset}_' + settings
    if args.no_term_1 or args.no_term_2 or not args.correction or not args.fine_tuning or not args.dynamic_confidence:
        rootpath = f'./results/ablation_study/{settings}/'
    else:
        rootpath = f'./results/{settings}/'

    if not os.path.exists(rootpath):
        os.makedirs(rootpath)

    if args.dataset == 'cifar10':
        category_names = ['airplane', 'automobile', 'bird', 'bat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    elif args.dataset == 'cifar100':
        category_names = ['apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle', 'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel', 'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock', 'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur', 'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster', 'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion', 'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse', 'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear', 'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine', 'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose', 'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake', 'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table', 'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout', 'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm']
    elif args.dataset == 'clothing1m':
        category_names = ['T-Shirt', 'Shirt', 'Knitwear', 'Chiffon', 'Sweater', 'Hoodie', 'Windbreaker', 'Jacket', 'Downcoat', 'Suit','Shawl','Dress','Vest','Underwear']

    if args.iid:
        dataset_train, dataset_test, dict_users = get_dataset(args)
    else:
        dataset_train, dataset_test, dict_users, class_mat = get_dataset(args)
        visual_non_iid(args, class_mat, category_names, rootpath)

    # Prepare optional proxy data for client similarity estimation.
    if args.size_p != 0:
        dataset_proxy = get_proxy_datset(dataset_test,args)
        print(f'Proxy dataset {args.proxy_dataset} has size: {len(dataset_proxy)} samples')
    else:
        dataset_proxy = None
        print('No proxy dataset')
    if dataset_proxy is not None:
        proxy_loader = torch.utils.data.DataLoader(dataset=dataset_proxy, batch_size=100, shuffle=False)

    # Inject configured label noise before federated training starts.
    y_train = np.array(dataset_train.targets)
    print('\n---------------------- Add Noise ----------------------\n')
    y_train_noisy, gamma_s, real_noise_level = add_noise(args, y_train, dict_users)
    print('\n-----------------------------------------------------\n')
    dataset_train.targets = y_train_noisy
    noise_level = np.mean(y_train != y_train_noisy)
    df_real_noise_level = {'init noise level':[noise_level]}
    df_nl = pd.DataFrame(df_real_noise_level)
    df_nl.to_csv(rootpath + 'noise_level_whole.csv')

    txtpath = rootpath + '%s_%s_%s_Seed_%d' % (
        args.noise_type, args.dataset, args.model, args.seed)

    if args.iid:
        txtpath += "_IID"
    else:
        txtpath += "_nonIID"
    if args.fine_tuning:
        txtpath += "_FT"
    if args.correction:
        txtpath += "_CORR"
    if args.mixup:
        txtpath += "_Mix"

    f_acc = open(txtpath + '_acc.txt', 'a')

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Build independent model instances for global, local, and best checkpoints.
    netglob = build_model(args)
    net_local = build_model(args)
    best_netglob = build_model(args)

    client_p_index = np.where(gamma_s == 0)[0]
    client_n_index = np.where(gamma_s > 0)[0]
    df_is_noise = pd.DataFrame(gamma_s)
    df_is_noise.to_csv(rootpath + 'is_noise.csv',header=False,index=False)
    if args.dataset != 'clothing1m':
        client_selected = np.random.choice(client_n_index, 5, replace=False)
    else:
        client_selected = []

    criterion = nn.CrossEntropyLoss(reduction='none')
    sim_per_client = np.zeros((args.num_users, args.num_users))
    loss_accumulative_whole = np.zeros(len(y_train))
    best_acc = 0.0
    n_clusters = 2
    normalized_acc = np.zeros(args.num_users)
    LID_accumulative_client = np.zeros(args.num_users)
    dict_nl = {'rnl':real_noise_level}

    for iteration in tqdm(range(args.iteration1), file=sys.stdout):

        path = "iteration_%d"%(iteration)

        loss_whole = np.zeros(len(y_train))

        output_whole = ([ [] for _ in range(args.num_users) ])
        LID_client = np.zeros(args.num_users)
        if not os.path.exists(rootpath + 'UMAP/'):
            os.makedirs(rootpath + 'UMAP/')
        if iteration == 0:
            mu_list = np.zeros(args.num_users)
            estimated_noisy_level = np.zeros(args.num_users)

        # Broadcast the current global model and collect local client updates.
        prob = [1 / args.num_users] * args.num_users
        for _ in range(int(1/args.frac1)):
            idxs_users = np.random.choice(range(args.num_users), int(args.num_users*args.frac1), p=prob,replace=False)
            w_locals =  []
            for idx in idxs_users:
                client = "client_%d"%(idx)
                if not os.path.exists(rootpath+ 'data_features/'+path+'/'+client+'/'):
                    os.makedirs(rootpath+'data_features/'+path+'/'+client+'/')
                prob[idx] = 0
                if sum(prob) > 0:
                    prob = [prob[i] / sum(prob) for i in range(len(prob))]

                net_local.load_state_dict(netglob.state_dict())
                sample_idx = np.array(list(dict_users[idx]))
                dataset_client = Subset(dataset_train, sample_idx)
                loader = torch.utils.data.DataLoader(dataset=dataset_client, batch_size=100, shuffle=False)
                
                # Train locally from the current global model.
                local = LocalUpdate(args=args, dataset=dataset_train, idxs=sample_idx)
                w, loss_t1 ,loss = local.update_weights(net=copy.deepcopy(net_local).to(args.device), seed=args.seed,
                                    w_g=netglob.to(args.device), epoch=args.local_ep, mu=mu_list[idx], conf = 0)
                net_local.load_state_dict(copy.deepcopy(w))
                w_locals.append(copy.deepcopy(w))
                acc_t = globaltest(copy.deepcopy(net_local).to(args.device), dataset_test, args)
                normalized_acc[idx] = acc_t
                if best_acc < acc_t:
                    best_acc = acc_t
                    best_netglob.load_state_dict(copy.deepcopy(w))

                local_output, loss_per_sample = get_output(loader, net_local.to(args.device), args, False, criterion)

                proxy_output, _proxy_loss = get_output(proxy_loader, net_local.to(args.device), args, False, criterion, True)

                output_whole[idx] = proxy_output

                # Persist client-local model outputs for later analysis.
                df_local_labels = pd.DataFrame(y_train[sample_idx])
                df_local_labels.to_csv(rootpath+'data_features/'+path+'/'+client+'/local_labels.tsv',header=False,index=False)
                df_local_output = pd.DataFrame(local_output).astype("float")
                df_local_output.to_csv(rootpath+'data_features/'+path+'/'+client+'/local_output.tsv',sep='\t',header=False,index=False)
                df_local_loss = pd.DataFrame(loss_per_sample).astype("float")
                df_local_loss.to_csv(rootpath+'data_features/'+path+'/'+client+'/local_loss.tsv',sep='\t',header=False,index=False)

                # Persist proxy outputs used for cross-client similarity.
                df_global_labels = pd.DataFrame(np.array(dataset_proxy.targets))
                df_global_labels.to_csv(rootpath+'data_features/'+path+'/'+client+'/global_labels.tsv',header=False,index=False)
                df_global_output = pd.DataFrame(proxy_output).astype("float")
                df_global_output.to_csv(rootpath+'data_features/'+path+'/'+client+'/global_output.tsv',sep='\t',header=False,index=False)

                f_acc.write("iteration %d | round %02d | client %02d  |  loss_ce: %07.4f | loss_all: %07.4f  |  acc: %.4f | best acc: %.4f \n" \
                        % (iteration, _, idx, loss_t1, loss, acc_t, best_acc))
                f_acc.flush()

                loss_whole[sample_idx] = loss_per_sample
                LID_local = list(lid_term(local_output, local_output,args.LID_k))
                LID_client[idx] = np.mean(LID_local)
            dict_len = [len(dict_users[idx]) for idx in idxs_users]
            w_glob = FedAvg(w_locals, dict_len)

            netglob.load_state_dict(copy.deepcopy(w_glob))
        LID_client = np.multiply(LID_client,(1+estimated_noisy_level))
        loss_accumulative_whole = loss_accumulative_whole + np.array(loss_whole)
        LID_accumulative_client = LID_accumulative_client + np.array(LID_client)
        normalized_acc = normalized_acc / np.max(normalized_acc)

        # Compute proxy-output similarity between clients.
        if dataset_proxy is not None:
            for idx_a in range(args.num_users):
                for idx_b in range(idx_a+1,args.num_users):
                    sim_per_samples = js_divergence(output_whole[idx_a], output_whole[idx_b])
                    sim_per_sample = np.mean(sim_per_samples)
                    sim_per_client[idx_a][idx_b] += sim_per_sample
                    sim_per_client[idx_b][idx_a] += sim_per_sample

            df_sim = pd.DataFrame(sim_per_client)
            df_sim.to_csv(rootpath + f'sim_per_client_iteration_{iteration}.csv',index=False,header=False,sep='\t')

            if n_clusters > 1:
                with nostdout():
                    print(f'---------------------- Clustering Round {iteration} ----------------------')
                vote = []
                for i in range(9):
                    gmm = GaussianMixture(n_components=2, random_state=i).fit(sim_per_client)
                    gmm_pred = gmm.predict(sim_per_client)
                    noisy_clients = np.where(gmm_pred == np.argmax(gmm.means_.sum(1)))[0]
                    noisy_clients = set(list(noisy_clients))
                    vote.append(noisy_clients)
                cnt = []
                for i in vote:
                    cnt.append(vote.count(i))
                clients_set1 = list(vote[cnt.index(max(cnt))])
                clients_set2 = list(set(list(np.arange(args.num_users))) - set(clients_set1))
                LID_set1 = np.mean(LID_accumulative_client[clients_set1])
                LID_set2 = np.mean(LID_accumulative_client[clients_set2])
                noisy_clients = clients_set1 if LID_set1 > LID_set2 else clients_set2
                clean_clients = list(set(list(np.arange(args.num_users))) - set(noisy_clients))
                if args.dataset != 'clothing1m':
                    error_clean_client = [_ for _ in clean_clients if _ not in client_p_index]
                    error_noisy_client = [_ for _ in noisy_clients if _ not in client_n_index]
                    with nostdout():
                        print('Error clean clients: ',error_clean_client)
                        print('Error noisy clients: ',error_noisy_client)

                # Visualize clean/noisy client clusters in two dimensions.
                clusterable_embedding = umap.UMAP(
                    n_neighbors=10,
                    min_dist=0.0,
                    n_components=2,
                    random_state=args.seed,
                ).fit_transform(sim_per_client)

                labels_str = ['Clean','Noisy']
                plt.figure()
                for i in range(n_clusters):
                    plt.scatter(clusterable_embedding[gamma_s == i, 0] , clusterable_embedding[gamma_s == i , 1] , label = labels_str[i])
                plt.legend()
                plt.savefig(rootpath + f'UMAP/UMAP_iteration_{iteration}.png')

            # Report clustering quality when ground-truth synthetic noise is known.
            if args.dataset != 'clothing1m':
                cluster_labels = np.zeros(args.num_users)
                cluster_labels[clean_clients] = 0
                cluster_labels[noisy_clients] = 1
                acc_cluster = np.where(cluster_labels == gamma_s)[0].shape[0]/len(cluster_labels)
                with nostdout():
                    print("iteration %d, acc of clutering noisy/clean client: %.4f" % (iteration, acc_cluster))

            # Estimate each noisy client's label-noise ratio from accumulated losses.
            estimated_noisy_level = np.zeros(args.num_users)

            for noisy_client in noisy_clients:
                sample_idx = np.array(list(dict_users[noisy_client]))
                loss = np.array(loss_accumulative_whole[sample_idx])
                gmm_loss = GaussianMixture(n_components=2, random_state=args.seed).fit(np.array(loss).reshape(-1, 1))
                labels_loss = gmm_loss.predict(np.array(loss).reshape(-1, 1))
                gmm_clean_label_loss = np.argsort(gmm_loss.means_[:, 0])[0]

                pred_n = np.where(labels_loss.flatten() != gmm_clean_label_loss)[0]
                estimated_noisy_level[noisy_client] = len(pred_n) / len(sample_idx)

            dict_nl[f'estimated_it_{iteration}'] = estimated_noisy_level
            df_mu = pd.DataFrame(dict_nl)
            df_mu.to_csv(rootpath + 'noisy_level.csv')


    if args.fine_tuning:
            args.beta = 2
            if args.size_p != 0:
                prob_clean = [1 / len(clean_clients)] * len(clean_clients)
                prob_noisy = [1 / len(noisy_clients)] * len(noisy_clients)
                num_choice_c_c = max(int(np.round(args.frac2*len(clean_clients))),1)
                num_choice_c_n = max(int(num_choice_c_c/2),1)
            else:
                num_choice_c = max(int(args.frac2 * args.num_users), 1)
            prev_acc = 0
            pred_accumulator = {}  # Accumulated softmax outputs for stable relabeling
            for iteration in tqdm(range(args.rounds1), file=sys.stdout):
                # Warmup + Cosine annealing LR schedule for Stage 2
                lr_min = 0.001
                warmup_rounds = 20
                if iteration < warmup_rounds:
                    current_lr = lr_min + (args.lr - lr_min) * iteration / warmup_rounds
                else:
                    progress = (iteration - warmup_rounds) / (args.rounds1 - warmup_rounds)
                    current_lr = lr_min + 0.5 * (args.lr - lr_min) * (1 + math.cos(math.pi * progress))

                path = "stage_2_iteration_%d"%(iteration)
                loss_whole = np.zeros(len(y_train))

                # Select clean and noisy clients for fine-tuning.
                if args.size_p != 0:
                    mu_list = estimated_noisy_level
                    clean_client = np.random.choice(clean_clients, num_choice_c_c, p=prob_clean, replace=False)
                    noisy_client = np.random.choice(noisy_clients, num_choice_c_n, p=prob_noisy, replace=False)
                    idxs_users = np.append(clean_client, noisy_client)
                else:
                    idxs_users = np.random.choice(range(args.num_users), num_choice_c, replace=False)
                w_locals =  []
                for idx in idxs_users:
                    client = "client_%d"%(idx)
                    if not os.path.exists(rootpath+ 'data_features/'+path+'/'+client+'/'):
                        os.makedirs(rootpath+'data_features/'+path+'/'+client+'/')

                    net_local.load_state_dict(netglob.state_dict())
                    sample_idx = np.array(list(dict_users[idx]))
                    dataset_client = Subset(dataset_train, sample_idx)  
                    loader = torch.utils.data.DataLoader(dataset=dataset_client, batch_size=100, shuffle=False)

                    # Train the selected client with noise-aware regularization.
                    local = LocalUpdate(args=args, dataset=dataset_train, idxs=sample_idx)
                    if args.size_p != 0:
                        if idx in clean_clients:
                            w, loss_t1 ,loss = local.update_weights(net=copy.deepcopy(net_local).to(args.device), seed=args.seed,
                                                w_g=netglob.to(args.device), epoch=args.local_ep, mu=0, lr=current_lr, conf = 1 - normalized_acc[idx])
                        else:
                            w, loss_t1 ,loss = local.update_weights(net=copy.deepcopy(net_local).to(args.device), seed=args.seed,
                                                w_g=netglob.to(args.device), epoch=args.local_ep, mu=mu_list[idx], lr=current_lr, conf = 1- normalized_acc[idx])
                    else:
                        w, loss_t1 ,loss = local.update_weights(net=copy.deepcopy(net_local).to(args.device), seed=args.seed,
                                                 w_g=netglob.to(args.device), epoch=args.local_ep, mu=0, lr=current_lr, conf = 1- normalized_acc[idx])
                    net_local.load_state_dict(copy.deepcopy(w))
                    w_locals.append(copy.deepcopy(w))
                    normalized_acc[idx] = globaltest(copy.deepcopy(net_local).to(args.device), dataset_test, args)

                    local_output, loss_per_sample = get_output(loader, net_local.to(args.device), args, False, criterion)

                    # Persist selected client outputs during fine-tuning.
                    if idx in client_selected:
                        df_local_labels = pd.DataFrame(y_train[sample_idx])
                        df_local_labels.to_csv(rootpath+'data_features/'+path+'/'+client+'/local_labels.tsv',header=False,index=False)
                        df_local_output = pd.DataFrame(local_output).astype("float")
                        df_local_output.to_csv(rootpath+'data_features/'+path+'/'+client+'/local_output.tsv',sep='\t',header=False,index=False)
                        df_local_loss = pd.DataFrame(loss_per_sample).astype("float")
                        df_local_loss.to_csv(rootpath+'data_features/'+path+'/'+client+'/local_loss.tsv',sep='\t',header=False,index=False)

                    loss_whole[sample_idx] = loss_per_sample
                loss_accumulative_whole = loss_accumulative_whole + np.array(loss_whole)
                dict_len = [len(dict_users[idx]) for idx in idxs_users]
                # Improvement 2: Noise-aware aggregation — weight clients by cleanness
                rho_scores = [(1 - estimated_noisy_level[idx]) for idx in idxs_users]
                w_glob = noise_aware_aggregation(w_locals, dict_len, rho_scores)
                normalized_acc[idxs_users] /= np.max(normalized_acc[idxs_users])

                netglob.load_state_dict(copy.deepcopy(w_glob))
                acc_t_current = globaltest(copy.deepcopy(netglob).to(args.device), dataset_test, args)
                if best_acc < acc_t_current:
                    best_acc = acc_t_current
                    best_netglob.load_state_dict(copy.deepcopy(w_glob))
                if args.dynamic_confidence:
                    if acc_t_current > prev_acc:
                        args.confidence_thres *= (1 - args.lambda_conf)
                    else:
                        args.confidence_thres *= (1 + args.lambda_conf)
                    args.confidence_thres = max(0.45, min(args.confidence_thres, 0.9))
                prev_acc = acc_t_current
                f_acc.write("stage 2 iteration %d | client %s | acc: %.4f | best acc: %.4f | conf_thres: %.2f | lr: %.5f \n" \
                            % (iteration, idxs_users, acc_t_current, best_acc, args.confidence_thres, current_lr))
                f_acc.flush()
                
                
                estimated_noisy_level = np.zeros(args.num_users)
                if args.size_p != 0:
                    for noisy_client in noisy_clients:
                        sample_idx = np.array(list(dict_users[noisy_client]))
                        loss = np.array(loss_accumulative_whole[sample_idx])
                        gmm_loss = GaussianMixture(n_components=2, random_state=args.seed).fit(np.array(loss).reshape(-1, 1))
                        labels_loss = gmm_loss.predict(np.array(loss).reshape(-1, 1))
                        gmm_clean_label_loss = np.argsort(gmm_loss.means_[:, 0])[0]

                        pred_n = np.where(labels_loss.flatten() != gmm_clean_label_loss)[0]
                        estimated_noisy_level[noisy_client] = len(pred_n) / len(sample_idx)

                    if args.correction:
                        for idx in noisy_clients:
                            sample_idx = np.array(list(dict_users[idx]))
                            dataset_client = Subset(dataset_train, sample_idx)
                            loader = torch.utils.data.DataLoader(dataset=dataset_client, batch_size=100, shuffle=False)
                            # Improvement 1: Use best model for relabeling
                            glob_output, _ = get_output(loader, best_netglob.to(args.device), args, False, criterion)

                            # Prediction accumulation: smooth predictions over rounds for stable relabeling
                            if idx not in pred_accumulator:
                                pred_accumulator[idx] = glob_output.copy()
                            else:
                                pred_accumulator[idx] = 0.4 * pred_accumulator[idx] + 0.6 * glob_output

                            smooth_output = pred_accumulator[idx]
                            y_predicted = np.argmax(smooth_output, axis=1)
                            # Only relabel when accumulated prediction disagrees with current label
                            current_labels = np.array(dataset_train.targets)[sample_idx]
                            relabel_idx = np.where(
                                (np.max(smooth_output, axis=1) > args.confidence_thres) &
                                (y_predicted != current_labels)
                            )[0]
                            y_train_noisy_new = np.array(dataset_train.targets)
                            y_train_noisy_new[sample_idx[relabel_idx]] = y_predicted[relabel_idx]
                            dataset_train.targets = y_train_noisy_new

                        df_real_noise_level[f'stage_2_it_{iteration}'] = [np.mean(y_train != y_train_noisy_new)]
                        df_nl = pd.DataFrame(df_real_noise_level)
                        df_nl.to_csv(rootpath + 'noise_level_whole.csv')


    f_acc.close()
