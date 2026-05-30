import itertools
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.simplefilter(action='ignore', category=RuntimeWarning)


def my_confusion_matrix(y_true, y_pred,args):
    """Build a confusion matrix for integer class labels."""
    N = args.num_classes
    cm = np.zeros((N,N))
    for n in range(y_true.shape[0]):
        cm[int(y_true[n]), int(y_pred[n])] += 1
    return cm 

def plot_confusion_matrix(cm, classes,
                          normalize=False,
                          title=None,
                          cmap=plt.cm.Blues,
                          mode=None):
    """Plot a confusion matrix with optional row normalization."""
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims = True)
        cm[np.where(np.isnan(cm))[0]] = np.NaN

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    if  mode == 'predict_vc_noise':
       plt.ylabel('Noise label')
       plt.xlabel('Predicted label')
    if mode == 'predict_vs_true':
       plt.ylabel('True label')
       plt.xlabel('Predicted label')
    if mode == 'noise_vs_true':
       plt.ylabel('True label')
       plt.xlabel('Noise label')
 

def visual_non_iid(args, class_mat, category_names, save_path):
    """Save class-distribution statistics and a stacked bar chart."""
    df = pd.DataFrame(data = class_mat, columns = category_names)
    df.to_csv(save_path+'non_iid_stat.csv')
    
    fig = plt.gcf()
    fig.set_size_inches(12, 10)
    title = r'p=%.2f, $\alpha_{Dir}=%.2f$'%(args.non_iid_prob_class,args.alpha_dirichlet)
    labels = [i for i in range(args.num_users)]
    data_cum = class_mat.cumsum(axis=1)
    category_colors = plt.get_cmap('tab20c')(
        np.linspace(0.15, 0.85, class_mat.shape[1]))
    plt.axes().get_xaxis().set_visible(True)
    plt.title(title, fontsize=15)
    plt.ylabel("Client", fontsize=15)
    plt.xlabel("Class distribution", fontsize=15)
    for i, (colname, color) in enumerate(zip(category_names, category_colors)):
        widths = class_mat[:, i]
        starts = data_cum[:, i] - widths
        plt.barh(labels, widths, left=starts, height=0.8,
                 label=colname, color=color)
        
    plt.legend(ncol=1,loc=(1.01,0.659), fontsize=10)
    plt.savefig(save_path+'non_iid_fig',dpi=300, bbox_inches = "tight")

def visual_non_iid_dots(args, class_mat, save_path):
    """Save a dot-size visualization of non-IID client class counts."""

    fig, ax = plt.subplots(figsize=(8, 22))
    classes = np.arange(0,args.num_classes)
    for idx in range(class_mat.shape[0]):

        y = np.ones(len(classes))*idx
        sc = ax.scatter(x=classes, y=y, c='red', s=(class_mat[idx]).astype(int))
        ax.hlines(y=idx,xmin=-1,xmax=class_mat.shape[1],color="blue",linewidth=0.5,zorder=0,linestyle='--')
    for c in classes:
        ax.vlines(x=c,ymin=-1,ymax=class_mat.shape[0],color="blue",linewidth=0.5,zorder=0,linestyle='--')

    ax.set_xlabel('class id')
    ax.set_ylabel('client id')

    ax.set_xticks(np.arange(class_mat.shape[1]))
    ax.set_yticks(np.arange(class_mat.shape[0]))
    ax.margins(x=0,y=0)
    title = r'p=%.2f, $\alpha_{Dir}=%.2f$'%(args.non_iid_prob_class,args.alpha_dirichlet)
    ax.set_title(title)

    handles, labels = sc.legend_elements(prop="sizes", alpha=0.5, color = 'red')
    ax.legend(handles, labels, loc="center left", title="# of samples", bbox_to_anchor=(1, 0.5),labelspacing = 1.0)
    plt.savefig(save_path+'non_iid_dots_fig',dpi=300, bbox_inches = "tight")

def visual_cnf_mat(args, idx=None, noise_level = None, true_labels=None, noise_labels=None, save_path=None, sub_path=None):
        """Save the noisy-label versus true-label confusion matrix for one client."""
        class_names = np.arange(0,args.num_classes)

        # Render and store the confusion matrix artifact.
        plt.figure(figsize=(10,8))
        conf_matrix = my_confusion_matrix(true_labels, noise_labels,args)
        plot_confusion_matrix(conf_matrix, classes=class_names, normalize=True, title='Client %d - %.4f'%(idx, noise_level),mode='noise_vs_true')
        savepath = save_path + '/' + sub_path +'_conf_noise_vs_true/'
        os.makedirs(savepath, exist_ok=True)
        savepath = savepath +  'client_'+ str(idx) + '_conf'
        plt.savefig(savepath,dpi=300, bbox_inches = "tight")
