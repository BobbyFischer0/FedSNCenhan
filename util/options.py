import argparse


def args_parser():
    """Parse command-line options for the federated learning experiment."""
    parser = argparse.ArgumentParser()

    # Configure federated training schedules and client sampling.
    parser.add_argument('--iteration1', type=int, default=5, help="enumerate iteration in preprocessing stage") #phase 1
    parser.add_argument('--rounds1', type=int, default=500, help="rounds of training in fine_tuning stage") #phase 2 (fine-tuning)
    parser.add_argument('--rounds2', type=int, default=200, help="rounds of training in usual training stage") 
    parser.add_argument('--local_ep', type=int, default=5, help="number of local epochs")
    parser.add_argument('--frac1', type=float, default=0.01, help="fraction of selected clients in preprocessing stage")
    parser.add_argument('--frac2', type=float, default=0.1, help="fraction of selected clients in fine-tuning and usual training stage")

    parser.add_argument('--num_users', type=int, default=100, help="number of uses: K")
    parser.add_argument('--local_bs', type=int, default=30, help="local batch size: B")
    parser.add_argument('--large_local_bs', type=int, default=30, help="large local batch size: LB")
    parser.add_argument('--normal_local_bs', type=int, default=10, help="normal local batch size: NB")
    parser.add_argument('--lr', type=float, default=0.03, help="learning rate")
    parser.add_argument('--momentum', type=float, default=0.5, help="SGD momentum, default 0.5")
    parser.add_argument('--beta', type=float, default=2, help="coefficient for local proximal, 0 for fedavg, 1 for fedprox, 2 for fedsnc,5 for noise fl")
    parser.add_argument('--T', type=int, default=2, help="temperatute for smoothing softmax")

    # Configure synthetic label noise and noise estimation.
    parser.add_argument('--LID_k', type=int, default=20, help="lid")
    parser.add_argument('--noise_type', type=str, default='symmetric', help="type of noise") #pairflip / synmetric
    parser.add_argument('--level_system_mix', type=float, default=0.5, help="fraction of mixed noise")
    parser.add_argument('--level_n_system', type=float, default=0.8, help="fraction of noisy clients") #rho
    parser.add_argument('--level_n_lowerb', type=float, default=0.5, help="lower bound of noise level")
    parser.add_argument('--level_n_upperb', type=float, default=0.9, help="upper bound of noise level")

    # Configure noisy-label correction.
    parser.add_argument('--relabel_ratio', type=float, default=0.5, help="proportion of relabeled samples among selected noisy samples")
    parser.add_argument('--confidence_thres', type=float, default=0.5, help="threshold of model's confidence on each sample")
    parser.add_argument('--lambda_conf', type=float, default=0.045, help="scaled ratio for confidence threshold") # use lambda_conf instead of lambda to avoid lambda being a reserved keyword in Python
    parser.add_argument('--ratio_set_thres', type=float, default=0.1, help="threshold of model's confidence on each sample")
    parser.add_argument('--clean_set_thres', type=float, default=0.1, help="threshold of estimated noise level to filter 'clean' set used in fine-tuning stage")

    # Enable or disable ablation-study components.
    parser.add_argument('--fine_tuning', action='store_true', help='whether to include fine-tuning stage')
    parser.add_argument('--usual_training', action='store_true', help='whether to include usual training stage')
    parser.add_argument('--correction', action='store_true', help='whether to correct noisy labels')
    parser.add_argument('--no_term_1', action='store_true', help='whether to include term 1 in the loss function')
    parser.add_argument('--no_term_2', action='store_true', help='whether to include term 2 in the loss function')
    parser.add_argument('--dynamic_confidence', action='store_true', help='whether to use dynamic confidence threshold')

    # Configure model, dataset, and reproducibility settings.
    parser.add_argument('--model', type=str, default='resnet18', help="model name")
    parser.add_argument('--dataset', type=str, default='cifar10', help="name of dataset")
    parser.add_argument('--proxy_dataset', type=str, default='cifar10', help="name of proxy dataset")
    parser.add_argument('--size_p', type=int, default=1000, help="size of proxy dataset")
    parser.add_argument('--pretrained', action='store_true', help="whether to use pre-trained model")
    parser.add_argument('--iid', action='store_true', help="i.i.d. or non-i.i.d.")
    parser.add_argument('--non_iid_prob_class', type=float, default=0.5, help="non iid sampling prob for class") #0.7 for Clothing1M
    parser.add_argument('--alpha_dirichlet', type=float, default=0.7) #10 for Clothing1M, 0.7 for CIFAR10/CIFAR100
    parser.add_argument('--num_classes', type=int, default=10, help="number of classes")
    parser.add_argument('--seed', type=int, default=13, help="random seed, default: 1")
    parser.add_argument('--mixup', action='store_false')
    parser.add_argument('--alpha', type=float, default=1, help="0.1,1,5")

    return parser.parse_args()
