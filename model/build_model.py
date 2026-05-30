import torch.nn as nn
import torchvision.models as models

from model.lenet import LeNet
from model.model_resnet import ResNet18, ResNet34
from model.model_resnet_official import ResNet50


def build_model(args):
    """Build and move the configured neural network to the target device."""
    if args.model == 'lenet':
        netglob = LeNet().to(args.device)

    elif args.model == 'resnet18':
        netglob = ResNet18(args.num_classes)
        netglob = netglob.to(args.device)

    elif args.model == 'resnet34':
        netglob = ResNet34(args.num_classes)
        netglob = netglob.to(args.device)

    elif args.model == 'resnet50':
        netglob = ResNet50(pretrained=False)
        if args.pretrained:
            model = models.resnet50(pretrained=True)
            netglob.load_state_dict(model.state_dict())
        netglob.fc = nn.Linear(2048, args.num_classes)
        netglob = netglob.to(args.device)

    elif args.model == 'vgg11':
        netglob = models.vgg11()
        netglob.fc = nn.Linear(4096, args.num_classes)
        netglob = netglob.to(args.device)

    else:
        raise ValueError(f'Unrecognized model: {args.model}')

    return netglob
