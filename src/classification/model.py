import torch
import torch.nn as nn
import torchvision.models as models

class DefectClassifier(nn.Module):
    """
    CNN classifier supporting ResNet18, ResNet50, and EfficientNet-B0.
    Implements standard fine-tuning architectures.
    """
    def __init__(self, model_name="resnet18", num_classes=6, pretrained=True):
        super(DefectClassifier, self).__init__()
        self.model_name = model_name.lower()
        self.num_classes = num_classes
        
        # Load backbone
        if self.model_name == "resnet18":
            if pretrained:
                weights = models.ResNet18_Weights.DEFAULT
            else:
                weights = None
            self.backbone = models.resnet18(weights=weights)
            in_features = self.backbone.fc.in_features
            # Replace final classification layer
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(in_features, num_classes)
            )
            
        elif self.model_name == "resnet50":
            if pretrained:
                weights = models.ResNet50_Weights.DEFAULT
            else:
                weights = None
            self.backbone = models.resnet50(weights=weights)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=0.4),
                nn.Linear(in_features, num_classes)
            )
            
        elif self.model_name == "efficientnet_b0":
            if pretrained:
                weights = models.EfficientNet_B0_Weights.DEFAULT
            else:
                weights = None
            self.backbone = models.efficientnet_b0(weights=weights)
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=0.3, inplace=True),
                nn.Linear(in_features, num_classes)
            )
            
        else:
            raise ValueError(f"Unsupported model: {model_name}. Choose from resnet18, resnet50, efficientnet_b0")

    def forward(self, x):
        return self.backbone(x)

    def freeze_backbone(self):
        """
        Freezes the entire backbone, leaving only the classifier head parameters active.
        """
        # Freeze all parameters
        for param in self.parameters():
            param.requires_grad = False
            
        # Unfreeze head
        if self.model_name in ["resnet18", "resnet50"]:
            for param in self.backbone.fc.parameters():
                param.requires_grad = True
        elif self.model_name == "efficientnet_b0":
            for param in self.backbone.classifier.parameters():
                param.requires_grad = True

    def unfreeze_backbone(self):
        """
        Unfreezes the entire backbone for fine-tuning.
        """
        for param in self.parameters():
            param.requires_grad = True

    def unfreeze_last_n_layers(self, n=2):
        """
        Freezes early layers and unfreezes the last n blocks or layer groups.
        """
        # First, unfreeze everything
        self.unfreeze_backbone()
        
        # Freezing logic based on model family
        if self.model_name in ["resnet18", "resnet50"]:
            # Standard ResNet: freeze layer1, layer2, etc.
            # List of blocks to freeze
            freeze_blocks = []
            if n <= 3:
                freeze_blocks.append(self.backbone.layer1)
            if n <= 2:
                freeze_blocks.append(self.backbone.layer2)
            if n <= 1:
                freeze_blocks.append(self.backbone.layer3)
                
            # Always freeze early stem (conv1, bn1)
            for param in self.backbone.conv1.parameters():
                param.requires_grad = False
            for param in self.backbone.bn1.parameters():
                param.requires_grad = False
                
            for block in freeze_blocks:
                for param in block.parameters():
                    param.requires_grad = False
                    
        elif self.model_name == "efficientnet_b0":
            # For EfficientNet, we can freeze early features blocks
            # Features list has 9 blocks/layers (0 to 8)
            features = self.backbone.features
            num_blocks = len(features)
            # Freeze up to block (num_blocks - n)
            freeze_limit = max(1, num_blocks - n)
            for i in range(freeze_limit):
                for param in features[i].parameters():
                    param.requires_grad = False
