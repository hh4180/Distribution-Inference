from collections import OrderedDict
from copy import deepcopy
import sys
from path import Path
import torch


_PROJECT_DIR = Path(__file__).parent.parent.parent.abspath()
sys.path.append(_PROJECT_DIR)
from src.config.utils import trainable_params
from torch.utils.data import Subset, DataLoader
from data.utils.datasets import DATASETS
from torchvision import models, transforms
from src.config.resnet import ResNet18
from src.config.vgg import VGG
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    # model = ResNet18().to(device)
    model = VGG("VGG16").to(device)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(5),
        transforms.ToTensor(),
    ])
    target_transform = None
    
    
    dateset = DATASETS["fer2013"](
        root=_PROJECT_DIR / "data" / "fer2013",
        transform=transform,
        target_transform=target_transform,
    )
    
    train_indices = range(10000)
    test_indices = range(10000, 12000)
    fit_indices = range(12000, 14000)
    
    trainLoader = DataLoader(Subset(dateset, indices=train_indices), batch_size=256, shuffle=True)
    testLoader = DataLoader(Subset(dateset, indices=test_indices), batch_size=128, shuffle=False)
    fitLoader = DataLoader(Subset(dateset, indices=fit_indices), batch_size=128, shuffle=True)
    
    # optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, weight_decay=5e-4)

    criterion = torch.nn.CrossEntropyLoss().to(device)
    
    for epoch in range(100):
        print(f"epoch: {epoch}")
        model.train()
        for x, y in trainLoader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            y_ = model(x)
            loss = criterion(y_, y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            correct = 0
            total = 0
            for x, y in testLoader:
                x, y = x.to(device), y.to(device)
                y_ = model(x)
                _, predicted = torch.max(y_, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
            print(f"epoch: {epoch}, accuracy: {correct / total}")
    
    
        trainable_params_name, init_trainable_params = trainable_params(model, requires_name=True)
        new_model = VGG("VGG16").to(device)
        # new_model = ResNet18().to(device)
        
        model_param: OrderedDict[str, torch.nn.Parameter] = OrderedDict(
            zip(trainable_params_name, deepcopy(init_trainable_params))
        )
        new_model.load_state_dict(model_param, strict=False)
        new_model.eval()
        for x, y in testLoader:
            x, y = x.to(device), y.to(device)
            y_ = new_model(x)
            _, predicted = torch.max(y_, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        print(f"new model accuracy: {correct / total}")
        
        new_model.train()
        for _ in range(15):
            with torch.no_grad():
                for x, y in fitLoader:
                    x, y = x.to(device), y.to(device)
                    y_ = new_model(x)
        
        new_model.eval()
        for x, y in testLoader:
            x, y = x.to(device), y.to(device)
            y_ = new_model(x)
            _, predicted = torch.max(y_, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        print(f"new model after retrain accuracy: {correct / total}")

    
        