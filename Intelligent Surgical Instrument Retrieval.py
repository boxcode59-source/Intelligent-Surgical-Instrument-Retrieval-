# ==========================================================
# GISIRF IMPLEMENTATION
# PART 1A : IMPORTS & GLOBAL CONFIGURATION
# ==========================================================

# ----------------------------------------------------------
# Install Required Libraries (Run once in Colab)
# ----------------------------------------------------------
# !pip install albumentations
# !pip install opencv-python
# !pip install timm
# !pip install pycocotools

# ----------------------------------------------------------
# Import Libraries
# ----------------------------------------------------------

import os
import cv2
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm

# PyTorch

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

# Albumentations

import albumentations as A
from albumentations.pytorch import ToTensorV2

# Sklearn

from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ----------------------------------------------------------
# Random Seed
# ----------------------------------------------------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print("Random Seed :", SEED)

# ----------------------------------------------------------
# Device
# ----------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device :", DEVICE)

# ----------------------------------------------------------
# Dataset Paths
# ----------------------------------------------------------

DATASET_DIR = "/content/Dataset"

TRAIN_IMAGE_DIR = os.path.join(DATASET_DIR, "images/train")
VAL_IMAGE_DIR   = os.path.join(DATASET_DIR, "images/val")
TEST_IMAGE_DIR  = os.path.join(DATASET_DIR, "images/test")

TRAIN_LABEL_DIR = os.path.join(DATASET_DIR, "labels/train")
VAL_LABEL_DIR   = os.path.join(DATASET_DIR, "labels/val")
TEST_LABEL_DIR  = os.path.join(DATASET_DIR, "labels/test")

METADATA_FILE = os.path.join(DATASET_DIR, "metadata.csv")

# ----------------------------------------------------------
# Image Settings
# ----------------------------------------------------------

IMAGE_SIZE = 640

CHANNELS = 3

BATCH_SIZE = 8

NUM_WORKERS = 2

# ----------------------------------------------------------
# Training Hyperparameters
# ----------------------------------------------------------

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

NUM_EPOCHS = 100

# ----------------------------------------------------------
# Surgical Instrument Classes
# ----------------------------------------------------------

CLASS_NAMES = [

    "Scalpel",

    "Straight_Dissection_Clamp",

    "Straight_Mayo_Scissors",

    "Curved_Mayo_Scissors"

]

NUM_CLASSES = len(CLASS_NAMES)

print("\nClasses")

for i, cls in enumerate(CLASS_NAMES):

    print(f"{i} --> {cls}")

# ----------------------------------------------------------
# Output Directories
# ----------------------------------------------------------

SAVE_DIR = "Outputs"

MODEL_DIR = os.path.join(SAVE_DIR, "Models")
RESULT_DIR = os.path.join(SAVE_DIR, "Results")
FIGURE_DIR = os.path.join(SAVE_DIR, "Figures")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

print("\nFolders Created Successfully")

# ----------------------------------------------------------
# Display Configuration
# ----------------------------------------------------------

plt.rcParams["figure.figsize"] = (10,8)
plt.rcParams["font.size"] = 14
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"

print("\nConfiguration Completed Successfully")

# ============================================================
# PART 2B
# Deformable Multi-Head Attention (DMHA)
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeformableMultiHeadAttention(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        dropout=0.1
    ):

        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.attention = nn.MultiheadAttention(

            embed_dim=embed_dim,

            num_heads=num_heads,

            dropout=dropout,

            batch_first=True

        )

        self.norm1 = nn.LayerNorm(embed_dim)

        self.norm2 = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(

            nn.Linear(embed_dim, embed_dim * 4),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(embed_dim * 4, embed_dim)

        )

    def forward(self, x):

        """
        Input

        x

        Shape

        (Batch, Tokens, Embedding)
        """

        identity = x

        attention_output, attention_weight = self.attention(

            query=x,

            key=x,

            value=x

        )

        x = identity + self.dropout(attention_output)

        x = self.norm1(x)

        identity = x

        x = self.ffn(x)

        x = identity + self.dropout(x)

        x = self.norm2(x)

        return x, attention_weight


# ============================================================
# Stack Multiple DMHA Layers
# ============================================================

class DMHAEncoder(nn.Module):

    def __init__(

        self,

        num_layers=2,

        embed_dim=256,

        num_heads=8

    ):

        super().__init__()

        self.layers = nn.ModuleList(

            [

                DeformableMultiHeadAttention(

                    embed_dim,

                    num_heads

                )

                for _ in range(num_layers)

            ]

        )

    def forward(self, x):

        attention_maps = []

        for layer in self.layers:

            x, attn = layer(x)

            attention_maps.append(attn)

        return x, attention_maps


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":

    dummy = torch.randn(

        2,

        400,

        256

    )

    model = DMHAEncoder(

        num_layers=2,

        embed_dim=256,

        num_heads=8

    )

    output, attention = model(dummy)

    print("--------------------------------")

    print("Input Shape")

    print(dummy.shape)

    print("--------------------------------")

    print("Output Shape")

    print(output.shape)

    print("--------------------------------")

    print("Number of Attention Maps")

    print(len(attention))
# ============================================================
# PART 2C
# Detection Head for ATPM
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class DetectionHead(nn.Module):

    def __init__(
            self,
            embed_dim=256,
            num_classes=4):

        super().__init__()

        self.embed_dim = embed_dim
        self.num_classes = num_classes

        # ------------------------------------
        # Shared Feature Layer
        # ------------------------------------

        self.shared = nn.Sequential(

            nn.Linear(embed_dim, 512),

            nn.GELU(),

            nn.Dropout(0.1),

            nn.Linear(512, 256),

            nn.GELU()

        )

        # ------------------------------------
        # Bounding Box Branch
        # ------------------------------------

        self.box_head = nn.Sequential(

            nn.Linear(256,128),

            nn.GELU(),

            nn.Linear(128,4),

            nn.Sigmoid()

        )

        # ------------------------------------
        # Classification Branch
        # ------------------------------------

        self.class_head = nn.Sequential(

            nn.Linear(256,128),

            nn.GELU(),

            nn.Linear(128,num_classes)

        )

        # ------------------------------------
        # Confidence Branch
        # ------------------------------------

        self.confidence_head = nn.Sequential(

            nn.Linear(256,64),

            nn.GELU(),

            nn.Linear(64,1),

            nn.Sigmoid()

        )

    # -------------------------------------------------

    def forward(self,x):

        """
        Input

        x

        Shape

        (Batch, Tokens, 256)

        """

        feature=self.shared(x)

        bbox=self.box_head(feature)

        cls_logits=self.class_head(feature)

        confidence=self.confidence_head(feature)

        cls_prob=F.softmax(cls_logits,dim=-1)

        return{

            "bbox":bbox,

            "class_logits":cls_logits,

            "class_prob":cls_prob,

            "confidence":confidence

        }


# ============================================================
# ATPM Detector
# ============================================================

class ATPMDetector(nn.Module):

    def __init__(
            self,
            backbone,
            dmha,
            num_classes=4):

        super().__init__()

        self.backbone=backbone

        self.dmha=dmha

        self.head=DetectionHead(

            embed_dim=256,

            num_classes=num_classes

        )

    def forward(self,image):

        # -------------------------------
        # Backbone
        # -------------------------------

        feature=self.backbone(image)

        # -------------------------------
        # DMHA
        # -------------------------------

        feature,attention=self.dmha(feature)

        # -------------------------------
        # Detection
        # -------------------------------

        output=self.head(feature)

        output["attention"]=attention

        return output


# ============================================================
# Dummy Backbone
# (Replace with RT-DETR Backbone in Part 2A)
# ============================================================

class DummyBackbone(nn.Module):

    def __init__(self):

        super().__init__()

    def forward(self,x):

        B=x.size(0)

        return torch.randn(B,400,256).to(x.device)


# ============================================================
# Dummy DMHA
# (Replace with Part 2B)
# ============================================================

class DummyDMHA(nn.Module):

    def forward(self,x):

        return x,None


# ============================================================
# Testing
# ============================================================

if __name__=="__main__":

    image=torch.randn(

        2,

        3,

        640,

        640

    )

    backbone=DummyBackbone()

    dmha=DummyDMHA()

    model=ATPMDetector(

        backbone,

        dmha,

        num_classes=4

    )

    output=model(image)

    print("--------------------------------")

    print("Bounding Boxes")

    print(output["bbox"].shape)

    print("--------------------------------")

    print("Class Logits")

    print(output["class_logits"].shape)

    print("--------------------------------")

    print("Class Probability")

    print(output["class_prob"].shape)

    print("--------------------------------")

    print("Confidence")

    print(output["confidence"].shape)


# ============================================================
# PART 2D
# ATPM Detection Loss
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# IoU Loss
# ============================================================

class IoULoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, pred_boxes, target_boxes):

        """
        pred_boxes  : [B,N,4]
        target_boxes: [B,N,4]

        Box Format

        x_center
        y_center
        width
        height
        """

        px = pred_boxes[...,0]
        py = pred_boxes[...,1]
        pw = pred_boxes[...,2]
        ph = pred_boxes[...,3]

        tx = target_boxes[...,0]
        ty = target_boxes[...,1]
        tw = target_boxes[...,2]
        th = target_boxes[...,3]

        # -----------------------------------------
        # Convert to x1,y1,x2,y2
        # -----------------------------------------

        p_x1 = px - pw/2
        p_y1 = py - ph/2
        p_x2 = px + pw/2
        p_y2 = py + ph/2

        t_x1 = tx - tw/2
        t_y1 = ty - th/2
        t_x2 = tx + tw/2
        t_y2 = ty + th/2

        # -----------------------------------------

        inter_x1 = torch.max(p_x1,t_x1)
        inter_y1 = torch.max(p_y1,t_y1)

        inter_x2 = torch.min(p_x2,t_x2)
        inter_y2 = torch.min(p_y2,t_y2)

        inter_area = (
            (inter_x2-inter_x1).clamp(min=0)
            *
            (inter_y2-inter_y1).clamp(min=0)
        )

        pred_area = pw*ph
        target_area = tw*th

        union = pred_area + target_area - inter_area

        iou = inter_area / (union + 1e-6)

        loss = 1 - iou

        return loss.mean()


# ============================================================
# ATPM Loss
# ============================================================

class ATPMLoss(nn.Module):

    def __init__(

        self,

        lambda_cls=1.0,

        lambda_bbox=5.0,

        lambda_iou=2.0,

        lambda_conf=1.0

    ):

        super().__init__()

        self.cls_loss = nn.CrossEntropyLoss()

        self.box_loss = nn.SmoothL1Loss()

        self.conf_loss = nn.BCELoss()

        self.iou_loss = IoULoss()

        self.lambda_cls = lambda_cls

        self.lambda_bbox = lambda_bbox

        self.lambda_iou = lambda_iou

        self.lambda_conf = lambda_conf

    def forward(

        self,

        prediction,

        target

    ):

        # ---------------------------------------
        # Prediction
        # ---------------------------------------

        pred_bbox = prediction["bbox"]

        pred_logits = prediction["class_logits"]

        pred_conf = prediction["confidence"]

        # ---------------------------------------
        # Target
        # ---------------------------------------

        gt_bbox = target["bbox"]

        gt_label = target["label"]

        gt_conf = target["confidence"]

        # ---------------------------------------
        # Classification
        # ---------------------------------------

        classification_loss = self.cls_loss(

            pred_logits.reshape(-1,pred_logits.shape[-1]),

            gt_label.reshape(-1)

        )

        # ---------------------------------------
        # Bounding Box
        # ---------------------------------------

        bbox_loss = self.box_loss(

            pred_bbox,

            gt_bbox

        )

        # ---------------------------------------
        # IoU
        # ---------------------------------------

        iou_loss = self.iou_loss(

            pred_bbox,

            gt_bbox

        )

        # ---------------------------------------
        # Confidence
        # ---------------------------------------

        confidence_loss = self.conf_loss(

            pred_conf,

            gt_conf

        )

        # ---------------------------------------
        # Total Loss
        # ---------------------------------------

        total_loss = (

            self.lambda_cls * classification_loss

            +

            self.lambda_bbox * bbox_loss

            +

            self.lambda_iou * iou_loss

            +

            self.lambda_conf * confidence_loss

        )

        return {

            "total_loss": total_loss,

            "classification_loss": classification_loss,

            "bbox_loss": bbox_loss,

            "iou_loss": iou_loss,

            "confidence_loss": confidence_loss

        }


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":

    B = 2
    N = 400
    C = 4

    prediction = {

        "bbox": torch.rand(B,N,4),

        "class_logits": torch.rand(B,N,C),

        "confidence": torch.rand(B,N,1)

    }

    target = {

        "bbox": torch.rand(B,N,4),

        "label": torch.randint(0,C,(B,N)),

        "confidence": torch.ones(B,N,1)

    }

    criterion = ATPMLoss()

    loss = criterion(

        prediction,

        target

    )

    print("--------------------------------------")

    for k,v in loss.items():

        print(f"{k:25s}: {v.item():.4f}")
# ==============================================================
# PART 3A
# Adaptive Spatial Retrieval Graph Network (ASRG-Net)
# Node Embedding + Dynamic Graph Construction
# ==============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------
# Node Embedding Layer
# --------------------------------------------------------------

class NodeEmbedding(nn.Module):

    def __init__(self,
                 input_dim=4,
                 embed_dim=64):

        super().__init__()

        self.embedding = nn.Sequential(

            nn.Linear(input_dim,64),

            nn.GELU(),

            nn.Linear(64,embed_dim),

            nn.LayerNorm(embed_dim)

        )

    def forward(self,bboxes):

        """
        Input

        bboxes

        Shape

        (B,N,4)

        x,y,w,h
        """

        return self.embedding(bboxes)


# --------------------------------------------------------------
# Relative Spatial Encoding
# --------------------------------------------------------------

class RelativeSpatialEncoding(nn.Module):

    def __init__(self):

        super().__init__()

    def forward(self,bboxes):

        """
        Output

        Relative Distance Matrix

        (B,N,N)
        """

        centers=bboxes[:,:,:2]

        distance=torch.cdist(

            centers,

            centers,

            p=2

        )

        return distance


# --------------------------------------------------------------
# Dynamic k-NN Graph
# --------------------------------------------------------------

class DynamicGraphBuilder(nn.Module):

    def __init__(self,k=6):

        super().__init__()

        self.k=k

    def forward(self,distance_matrix):

        """
        Input

        (B,N,N)

        Output

        Neighbor Index

        (B,N,k)
        """

        _,indices=torch.topk(

            distance_matrix,

            k=self.k+1,

            dim=-1,

            largest=False

        )

        indices=indices[:,:,1:]

        return indices


# --------------------------------------------------------------
# Edge Feature Construction
# --------------------------------------------------------------

class EdgeFeatureExtractor(nn.Module):

    def __init__(self):

        super().__init__()

    def forward(

        self,

        node_features,

        neighbor_index

    ):

        """
        node_features

        (B,N,C)

        neighbor_index

        (B,N,k)
        """

        B,N,C=node_features.shape

        k=neighbor_index.shape[-1]

        neighbors=[]

        for b in range(B):

            neighbors.append(

                node_features[b][neighbor_index[b]]

            )

        neighbors=torch.stack(neighbors)

        center=node_features.unsqueeze(2)

        edge_feature=torch.cat(

            [

                center.expand(-1,-1,k,-1),

                neighbors,

                neighbors-center

            ],

            dim=-1

        )

        return edge_feature


# --------------------------------------------------------------
# Complete Graph Construction Module
# --------------------------------------------------------------

class GraphConstructor(nn.Module):

    def __init__(

        self,

        embed_dim=64,

        k=6

    ):

        super().__init__()

        self.node_embedding=NodeEmbedding(

            input_dim=4,

            embed_dim=embed_dim

        )

        self.relative_encoding=RelativeSpatialEncoding()

        self.graph_builder=DynamicGraphBuilder(k)

        self.edge_feature=EdgeFeatureExtractor()

    def forward(self,bboxes):

        node=self.node_embedding(bboxes)

        distance=self.relative_encoding(bboxes)

        neighbor=self.graph_builder(distance)

        edge=self.edge_feature(

            node,

            neighbor

        )

        return{

            "node_embedding":node,

            "distance_matrix":distance,

            "neighbor_index":neighbor,

            "edge_feature":edge

        }


# ==============================================================
# Testing
# ==============================================================

if __name__=="__main__":

    B=2

    N=30

    bbox=torch.rand(

        B,

        N,

        4

    )

    model=GraphConstructor(

        embed_dim=64,

        k=6

    )

    output=model(bbox)

    print("----------------------------------")

    print("Node Embedding")

    print(output["node_embedding"].shape)

    print("----------------------------------")

    print("Distance Matrix")

    print(output["distance_matrix"].shape)

    print("----------------------------------")

    print("Neighbor Index")

    print(output["neighbor_index"].shape)

    print("----------------------------------")

    print("Edge Feature")

    print(output["edge_feature"].shape)

# ============================================================
# PART 3B
# Graph Relation Attention (GRA)
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Graph Relation Attention Layer
# ============================================================

class GraphRelationAttention(nn.Module):

    def __init__(self,
                 embed_dim=64,
                 num_heads=4,
                 dropout=0.1):

        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert embed_dim % num_heads == 0

        # Query
        self.query = nn.Linear(embed_dim, embed_dim)

        # Key
        self.key = nn.Linear(embed_dim, embed_dim)

        # Value
        self.value = nn.Linear(embed_dim, embed_dim)

        # Output
        self.output = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)

        self.norm = nn.LayerNorm(embed_dim)


    def forward(self, node_feature, neighbor_index):

        """
        node_feature

        (B,N,C)

        neighbor_index

        (B,N,K)
        """

        B,N,C = node_feature.shape
        K = neighbor_index.shape[-1]

        Q = self.query(node_feature)
        K_feature = self.key(node_feature)
        V_feature = self.value(node_feature)

        # -----------------------------
        # Gather Neighbor Features
        # -----------------------------

        neighbors = []

        for b in range(B):

            neighbors.append(

                K_feature[b][neighbor_index[b]]

            )

        neighbors = torch.stack(neighbors)

        values = []

        for b in range(B):

            values.append(

                V_feature[b][neighbor_index[b]]

            )

        values = torch.stack(values)

        # -----------------------------
        # Attention Score
        # -----------------------------

        Q = Q.unsqueeze(2)

        attention = (

            Q * neighbors

        ).sum(-1)

        attention = attention / (C ** 0.5)

        attention = F.softmax(

            attention,

            dim=-1

        )

        attention = self.dropout(attention)

        # -----------------------------
        # Graph Aggregation
        # -----------------------------

        aggregated = (

            attention.unsqueeze(-1)

            *

            values

        ).sum(2)

        output = self.output(aggregated)

        output = self.norm(

            node_feature + output

        )

        return output, attention


# ============================================================
# Graph Attention Block
# ============================================================

class GraphAttentionBlock(nn.Module):

    def __init__(self,
                 embed_dim=64):

        super().__init__()

        self.gra = GraphRelationAttention(embed_dim)

        self.ffn = nn.Sequential(

            nn.Linear(embed_dim,128),

            nn.GELU(),

            nn.Linear(128,embed_dim)

        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self,node,neighbor):

        x,attn = self.gra(

            node,

            neighbor

        )

        residual = x

        x = self.ffn(x)

        x = self.norm(

            residual + x

        )

        return x,attn


# ============================================================
# Multi-layer Graph Attention Encoder
# ============================================================

class GraphEncoder(nn.Module):

    def __init__(self,
                 embed_dim=64,
                 num_layers=3):

        super().__init__()

        self.layers = nn.ModuleList(

            [

                GraphAttentionBlock(embed_dim)

                for _ in range(num_layers)

            ]

        )

    def forward(self,node,neighbor):

        attention_maps = []

        for layer in self.layers:

            node,attn = layer(

                node,

                neighbor

            )

            attention_maps.append(attn)

        return node,attention_maps


# ============================================================
# Testing
# ============================================================

if __name__=="__main__":

    B = 2
    N = 30
    C = 64
    K = 6

    node = torch.rand(

        B,

        N,

        C

    )

    neighbor = torch.randint(

        0,

        N,

        (

            B,

            N,

            K

        )

    )

    model = GraphEncoder(

        embed_dim=64,

        num_layers=3

    )

    feature,attention = model(

        node,

        neighbor

    )

    print("-----------------------------------")
    print("Graph Feature Shape")
    print(feature.shape)

    print("-----------------------------------")
    print("Number of Attention Maps")
    print(len(attention))

    print("-----------------------------------")
    print("Attention Shape")
    print(attention[0].shape)

# ============================================================
# PART 3C
# Adaptive Spatial Reasoning & Graph Feature Fusion
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Graph Feature Fusion
# ============================================================

class GraphFeatureFusion(nn.Module):

    def __init__(self,
                 embed_dim=64):

        super().__init__()

        self.local_projection = nn.Sequential(

            nn.Linear(embed_dim, embed_dim),

            nn.GELU(),

            nn.LayerNorm(embed_dim)

        )

        self.global_projection = nn.Sequential(

            nn.Linear(embed_dim, embed_dim),

            nn.GELU(),

            nn.LayerNorm(embed_dim)

        )

        self.fusion = nn.Sequential(

            nn.Linear(embed_dim * 2, embed_dim),

            nn.GELU(),

            nn.Dropout(0.1),

            nn.Linear(embed_dim, embed_dim)

        )

    def forward(self, node_feature):

        """
        node_feature

        Shape

        (B,N,C)
        """

        # -------------------------------------
        # Local Feature
        # -------------------------------------

        local_feature = self.local_projection(node_feature)

        # -------------------------------------
        # Global Feature
        # -------------------------------------

        global_feature = torch.mean(

            node_feature,

            dim=1,

            keepdim=True

        )

        global_feature = self.global_projection(

            global_feature

        )

        global_feature = global_feature.expand_as(

            local_feature

        )

        # -------------------------------------
        # Feature Fusion
        # -------------------------------------

        fusion = torch.cat(

            [

                local_feature,

                global_feature

            ],

            dim=-1

        )

        fusion = self.fusion(fusion)

        return fusion


# ============================================================
# Spatial Reasoning Block
# ============================================================

class SpatialReasoningBlock(nn.Module):

    def __init__(self,
                 embed_dim=64):

        super().__init__()

        self.attention = nn.MultiheadAttention(

            embed_dim,

            num_heads=4,

            batch_first=True

        )

        self.norm1 = nn.LayerNorm(embed_dim)

        self.norm2 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(

            nn.Linear(embed_dim, embed_dim * 4),

            nn.GELU(),

            nn.Linear(embed_dim * 4, embed_dim)

        )

    def forward(self, x):

        residual = x

        attn, weights = self.attention(

            x,

            x,

            x

        )

        x = self.norm1(

            residual + attn

        )

        residual = x

        x = self.ffn(x)

        x = self.norm2(

            residual + x

        )

        return x, weights


# ============================================================
# Global Scene Representation
# ============================================================

class SceneRepresentation(nn.Module):

    def __init__(self,
                 embed_dim=64,
                 output_dim=256):

        super().__init__()

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Sequential(

            nn.Linear(embed_dim,128),

            nn.GELU(),

            nn.Linear(128,output_dim)

        )

    def forward(self,x):

        x = x.permute(

            0,

            2,

            1

        )

        x = self.pool(x)

        x = x.squeeze(-1)

        x = self.fc(x)

        return x


# ============================================================
# Complete ASRG-Net
# ============================================================

class ASRGNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.fusion = GraphFeatureFusion()

        self.reasoning = SpatialReasoningBlock()

        self.scene = SceneRepresentation()

    def forward(self,node_feature):

        fused = self.fusion(

            node_feature

        )

        refined, attention = self.reasoning(

            fused

        )

        scene_feature = self.scene(

            refined

        )

        return {

            "graph_feature": refined,

            "scene_feature": scene_feature,

            "attention": attention

        }


# ============================================================
# Testing
# ============================================================

if __name__=="__main__":

    B = 2
    N = 30
    C = 64

    node = torch.randn(

        B,

        N,

        C

    )

    model = ASRGNet()

    output = model(node)

    print("-----------------------------------")
    print("Graph Feature")
    print(output["graph_feature"].shape)

    print("-----------------------------------")
    print("Scene Feature")
    print(output["scene_feature"].shape)

    print("-----------------------------------")
    print("Attention")
    print(output["attention"].shape)


# ============================================================
# PART 4A
# Context-Aware Accessibility Learning Network (CAL-Net)
# Context Encoding Module
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Context Encoding
# ============================================================

class ContextEncoder(nn.Module):

    def __init__(
        self,
        input_dim=256,
        hidden_dim=256,
        num_heads=8,
        dropout=0.1
    ):

        super().__init__()

        # Multi-head Context Attention
        self.context_attention = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(input_dim)

        self.dropout = nn.Dropout(dropout)

        # Feed Forward Network
        self.ffn = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_dim, input_dim)

        )

        self.norm2 = nn.LayerNorm(input_dim)

    def forward(self, x):

        """
        x

        Shape

        (Batch, Nodes, 256)

        """

        residual = x

        context_feature, attention = self.context_attention(

            query=x,

            key=x,

            value=x

        )

        x = residual + self.dropout(context_feature)

        x = self.norm1(x)

        residual = x

        x = self.ffn(x)

        x = residual + self.dropout(x)

        x = self.norm2(x)

        return x, attention


# ============================================================
# Global Context Pooling
# ============================================================

class GlobalContextPooling(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):

        x = x.permute(0,2,1)

        x = self.pool(x)

        x = x.squeeze(-1)

        return x


# ============================================================
# Context Representation
# ============================================================

class ContextRepresentation(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = ContextEncoder()

        self.global_pool = GlobalContextPooling()

    def forward(self, graph_feature):

        context, attention = self.encoder(

            graph_feature

        )

        global_context = self.global_pool(

            context

        )

        return {

            "context_feature": context,

            "global_context": global_context,

            "attention": attention

        }


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":

    B = 2

    N = 30

    graph_feature = torch.randn(

        B,

        N,

        256

    )

    model = ContextRepresentation()

    output = model(graph_feature)

    print("----------------------------------")

    print("Context Feature")

    print(output["context_feature"].shape)

    print("----------------------------------")

    print("Global Context")

    print(output["global_context"].shape)

    print("----------------------------------")

    print("Attention")

    print(output["attention"].shape)

# ============================================================
# PART 4B
# Occlusion Attention Module (CAL-Net)
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# Occlusion Attention
# ============================================================

class OcclusionAttention(nn.Module):

    def __init__(
            self,
            embed_dim=256,
            num_heads=8,
            dropout=0.1):

        super().__init__()

        self.embed_dim = embed_dim

        self.self_attention = nn.MultiheadAttention(

            embed_dim=embed_dim,

            num_heads=num_heads,

            dropout=dropout,

            batch_first=True

        )

        self.norm1 = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(

            nn.Linear(embed_dim,512),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(512,embed_dim)

        )

        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self,x):

        residual = x

        attention_feature, attention_map = self.self_attention(

            query=x,

            key=x,

            value=x

        )

        x = residual + self.dropout(attention_feature)

        x = self.norm1(x)

        residual = x

        x = self.ffn(x)

        x = residual + self.dropout(x)

        x = self.norm2(x)

        return x, attention_map


# ============================================================
# Occlusion Score Prediction
# ============================================================

class OcclusionPredictor(nn.Module):

    def __init__(self,
                 embed_dim=256):

        super().__init__()

        self.predictor = nn.Sequential(

            nn.Linear(embed_dim,128),

            nn.GELU(),

            nn.Dropout(0.1),

            nn.Linear(128,64),

            nn.GELU(),

            nn.Linear(64,1),

            nn.Sigmoid()

        )

    def forward(self,x):

        """
        Output

        (Batch, Nodes,1)

        Score

        0 -> Fully Visible

        1 -> Highly Occluded
        """

        return self.predictor(x)


# ============================================================
# Visibility Confidence
# ============================================================

class VisibilityEstimator(nn.Module):

    def forward(self, occlusion_score):

        visibility = 1.0 - occlusion_score

        return visibility


# ============================================================
# Complete Occlusion Module
# ============================================================

class CALOcclusionModule(nn.Module):

    def __init__(self):

        super().__init__()

        self.attention = OcclusionAttention()

        self.occlusion = OcclusionPredictor()

        self.visibility = VisibilityEstimator()

    def forward(self,context_feature):

        feature,attention = self.attention(

            context_feature

        )

        occlusion_score = self.occlusion(

            feature

        )

        visibility = self.visibility(

            occlusion_score

        )

        return{

            "feature":feature,

            "attention":attention,

            "occlusion_score":occlusion_score,

            "visibility_score":visibility

        }


# ============================================================
# Testing
# ============================================================

if __name__=="__main__":

    B = 2

    N = 30

    feature = torch.randn(

        B,

        N,

        256

    )

    model = CALOcclusionModule()

    output = model(feature)

    print("--------------------------------")

    print("Refined Feature")

    print(output["feature"].shape)

    print("--------------------------------")

    print("Attention Map")

    print(output["attention"].shape)

    print("--------------------------------")

    print("Occlusion Score")

    print(output["occlusion_score"].shape)

    print("--------------------------------")

    print("Visibility Score")

    print(output["visibility_score"].shape)

# ============================================================
# PART 4C
# Accessibility Learning Module (CAL-Net)
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# Reachability Network
# ============================================================

class ReachabilityNetwork(nn.Module):

    def __init__(self,
                 input_dim=256):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim,256),

            nn.GELU(),

            nn.Dropout(0.1),

            nn.Linear(256,128),

            nn.GELU(),

            nn.Linear(128,1),

            nn.Sigmoid()

        )

    def forward(self,x):

        return self.network(x)


# ============================================================
# Accessibility Network
# ============================================================

class AccessibilityNetwork(nn.Module):

    def __init__(self,
                 input_dim=258):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim,256),

            nn.GELU(),

            nn.Dropout(0.1),

            nn.Linear(256,128),

            nn.GELU(),

            nn.Linear(128,64),

            nn.GELU(),

            nn.Linear(64,1),

            nn.Sigmoid()

        )

    def forward(self,x):

        return self.network(x)


# ============================================================
# Retrieval Feasibility Network
# ============================================================

class RetrievalFeasibility(nn.Module):

    def __init__(self):

        super().__init__()

    def forward(self,

                reachability,

                accessibility,

                visibility):

        score = (

            reachability +

            accessibility +

            visibility

        ) / 3.0

        return score


# ============================================================
# Retrieval Priority Feature
# ============================================================

class PriorityFeatureGenerator(nn.Module):

    def __init__(self):

        super().__init__()

    def forward(self,

                feature,

                feasibility):

        priority = feature * feasibility

        return priority


# ============================================================
# Complete Accessibility Module
# ============================================================

class AccessibilityLearningModule(nn.Module):

    def __init__(self):

        super().__init__()

        self.reachability = ReachabilityNetwork()

        self.accessibility = AccessibilityNetwork()

        self.feasibility = RetrievalFeasibility()

        self.priority = PriorityFeatureGenerator()

    def forward(

            self,

            feature,

            visibility_score,

            occlusion_score):

        # ------------------------------------
        # Reachability
        # ------------------------------------

        reachability = self.reachability(

            feature

        )

        # ------------------------------------
        # Accessibility
        # Feature + Visibility + Occlusion
        # ------------------------------------

        access_input = torch.cat(

            [

                feature,

                visibility_score,

                occlusion_score

            ],

            dim=-1

        )

        accessibility = self.accessibility(

            access_input

        )

        # ------------------------------------
        # Retrieval Feasibility
        # ------------------------------------

        feasibility = self.feasibility(

            reachability,

            accessibility,

            visibility_score

        )

        # ------------------------------------
        # Priority Feature
        # ------------------------------------

        priority_feature = self.priority(

            feature,

            feasibility

        )

        return{

            "reachability":reachability,

            "accessibility":accessibility,

            "retrieval_feasibility":feasibility,

            "priority_feature":priority_feature

        }


# ============================================================
# Testing
# ============================================================

if __name__=="__main__":

    B = 2

    N = 30

    feature = torch.randn(

        B,

        N,

        256

    )

    visibility = torch.rand(

        B,

        N,

        1

    )

    occlusion = torch.rand(

        B,

        N,

        1

    )

    model = AccessibilityLearningModule()

    output = model(

        feature,

        visibility,

        occlusion

    )

    print("--------------------------------")

    print("Reachability")

    print(output["reachability"].shape)

    print("--------------------------------")

    print("Accessibility")

    print(output["accessibility"].shape)

    print("--------------------------------")

    print("Retrieval Feasibility")

    print(output["retrieval_feasibility"].shape)

    print("--------------------------------")

    print("Priority Feature")

    print(output["priority_feature"].shape)

# ============================================================
# PART 4D
# CAL-Net Fusion & Accessibility Prediction
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Feature Fusion
# ============================================================

class FeatureFusion(nn.Module):

    def __init__(self):

        super().__init__()

        self.fusion = nn.Sequential(

            nn.Linear(256*3,512),

            nn.GELU(),

            nn.Dropout(0.10),

            nn.Linear(512,256),

            nn.LayerNorm(256)

        )

    def forward(

        self,

        context_feature,

        occlusion_feature,

        priority_feature

    ):

        fusion = torch.cat(

            [

                context_feature,

                occlusion_feature,

                priority_feature

            ],

            dim=-1

        )

        fusion = self.fusion(fusion)

        return fusion


# ============================================================
# Accessibility Prediction
# ============================================================

class AccessibilityPredictor(nn.Module):

    def __init__(self):

        super().__init__()

        self.predictor = nn.Sequential(

            nn.Linear(256,128),

            nn.GELU(),

            nn.Linear(128,64),

            nn.GELU(),

            nn.Linear(64,1),

            nn.Sigmoid()

        )

    def forward(self,x):

        return self.predictor(x)


# ============================================================
# Retrieval Embedding Generator
# ============================================================

class RetrievalEmbedding(nn.Module):

    def __init__(self):

        super().__init__()

        self.embedding = nn.Sequential(

            nn.Linear(256,256),

            nn.GELU(),

            nn.Linear(256,256)

        )

    def forward(self,x):

        return self.embedding(x)


# ============================================================
# Global Scene Embedding
# ============================================================

class GlobalSceneEmbedding(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self,x):

        x = x.permute(0,2,1)

        x = self.pool(x)

        x = x.squeeze(-1)

        return x


# ============================================================
# Complete CAL-Net
# ============================================================

class CALNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.fusion = FeatureFusion()

        self.accessibility = AccessibilityPredictor()

        self.embedding = RetrievalEmbedding()

        self.global_pool = GlobalSceneEmbedding()

    def forward(

        self,

        context_feature,

        occlusion_feature,

        priority_feature

    ):

        # ----------------------------------
        # Feature Fusion
        # ----------------------------------

        fused_feature = self.fusion(

            context_feature,

            occlusion_feature,

            priority_feature

        )

        # ----------------------------------
        # Accessibility Prediction
        # ----------------------------------

        accessibility_score = self.accessibility(

            fused_feature

        )

        # ----------------------------------
        # Retrieval Embedding
        # ----------------------------------

        retrieval_embedding = self.embedding(

            fused_feature

        )

        # ----------------------------------
        # Global Scene Representation
        # ----------------------------------

        scene_embedding = self.global_pool(

            retrieval_embedding

        )

        return {

            "fused_feature": fused_feature,

            "accessibility_score": accessibility_score,

            "retrieval_embedding": retrieval_embedding,

            "scene_embedding": scene_embedding

        }


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":

    B = 2

    N = 30

    context = torch.randn(B,N,256)

    occlusion = torch.randn(B,N,256)

    priority = torch.randn(B,N,256)

    model = CALNet()

    output = model(

        context,

        occlusion,

        priority

    )

    print("--------------------------------------")

    print("Fused Feature")

    print(output["fused_feature"].shape)

    print("--------------------------------------")

    print("Accessibility Score")

    print(output["accessibility_score"].shape)

    print("--------------------------------------")

    print("Retrieval Embedding")

    print(output["retrieval_embedding"].shape)

    print("--------------------------------------")

    print("Scene Embedding")

    print(output["scene_embedding"].shape)

# ============================================================
# PART 5A
# Adaptive Retrieval Decision Network (ARD-Net)
# Retrieval Token Generator
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# Positional Encoding
# ============================================================

class PositionalEncoding(nn.Module):

    def __init__(self,
                 embed_dim=256,
                 max_length=500):

        super().__init__()

        pe = torch.zeros(max_length, embed_dim)

        position = torch.arange(
            0,
            max_length,
            dtype=torch.float
        ).unsqueeze(1)

        div_term = torch.exp(

            torch.arange(
                0,
                embed_dim,
                2
            ).float()

            *

            (-torch.log(torch.tensor(10000.0)) / embed_dim)

        )

        pe[:,0::2] = torch.sin(position * div_term)

        pe[:,1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self,x):

        x = x + self.pe[:,:x.size(1)]

        return x


# ============================================================
# Retrieval Token Generator
# ============================================================

class RetrievalTokenGenerator(nn.Module):

    def __init__(self,
                 input_dim=256,
                 token_dim=256):

        super().__init__()

        self.embedding = nn.Sequential(

            nn.Linear(input_dim,512),

            nn.GELU(),

            nn.Dropout(0.1),

            nn.Linear(512,token_dim)

        )

        self.position = PositionalEncoding(token_dim)

        self.norm = nn.LayerNorm(token_dim)

    def forward(self, retrieval_embedding):

        """
        retrieval_embedding

        Shape

        (Batch, Nodes,256)
        """

        token = self.embedding(

            retrieval_embedding

        )

        token = self.position(

            token

        )

        token = self.norm(

            token

        )

        return token


# ============================================================
# Token Refinement
# ============================================================

class TokenRefinement(nn.Module):

    def __init__(self,
                 embed_dim=256):

        super().__init__()

        self.refine = nn.Sequential(

            nn.Linear(embed_dim,embed_dim),

            nn.GELU(),

            nn.Linear(embed_dim,embed_dim)

        )

        self.norm = nn.LayerNorm(embed_dim)

    def forward(self,x):

        residual = x

        x = self.refine(x)

        x = self.norm(

            residual + x

        )

        return x


# ============================================================
# Retrieval Token Encoder
# ============================================================

class RetrievalTokenEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.generator = RetrievalTokenGenerator()

        self.refinement = TokenRefinement()

    def forward(self, retrieval_embedding):

        token = self.generator(

            retrieval_embedding

        )

        token = self.refinement(

            token

        )

        return token


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":

    B = 2

    N = 30

    retrieval_embedding = torch.randn(

        B,

        N,

        256

    )

    model = RetrievalTokenEncoder()

    token = model(

        retrieval_embedding

    )

    print("--------------------------------")

    print("Input")

    print(retrieval_embedding.shape)

    print("--------------------------------")

    print("Retrieval Tokens")

    print(token.shape)

# ============================================================
# PART 5B
# Adaptive Retrieval Decision Network (ARD-Net)
# Retrieval Priority Network
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Priority Attention
# ============================================================

class PriorityAttention(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        num_heads=8,
        dropout=0.1
    ):

        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm1 = nn.LayerNorm(embed_dim)

        self.ffn = nn.Sequential(

            nn.Linear(embed_dim,512),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(512,embed_dim)

        )

        self.norm2 = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self,x):

        residual = x

        out, attention = self.attention(

            x,

            x,

            x

        )

        x = self.norm1(

            residual + self.dropout(out)

        )

        residual = x

        out = self.ffn(x)

        x = self.norm2(

            residual + self.dropout(out)

        )

        return x, attention


# ============================================================
# Priority Predictor
# ============================================================

class PriorityPredictor(nn.Module):

    def __init__(self,
                 embed_dim=256):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(embed_dim,128),

            nn.GELU(),

            nn.Dropout(0.1),

            nn.Linear(128,64),

            nn.GELU(),

            nn.Linear(64,1)

        )

    def forward(self,x):

        priority = self.network(x)

        priority = torch.sigmoid(priority)

        return priority


# ============================================================
# Instrument Ranking
# ============================================================

class InstrumentRanking(nn.Module):

    def forward(self, priority_score):

        """
        priority_score

        Shape

        (B,N,1)
        """

        score = priority_score.squeeze(-1)

        ranking = torch.argsort(

            score,

            dim=1,

            descending=True

        )

        sorted_score, _ = torch.sort(

            score,

            dim=1,

            descending=True

        )

        return ranking, sorted_score


# ============================================================
# Retrieval Priority Network
# ============================================================

class RetrievalPriorityNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.priority_attention = PriorityAttention()

        self.priority_predictor = PriorityPredictor()

        self.ranking = InstrumentRanking()

    def forward(self, retrieval_tokens):

        refined_tokens, attention = self.priority_attention(

            retrieval_tokens

        )

        priority_score = self.priority_predictor(

            refined_tokens

        )

        ranking, sorted_score = self.ranking(

            priority_score

        )

        return {

            "refined_tokens": refined_tokens,

            "priority_score": priority_score,

            "ranking": ranking,

            "sorted_score": sorted_score,

            "attention": attention

        }


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":

    B = 2
    N = 30

    retrieval_tokens = torch.randn(

        B,

        N,

        256

    )

    model = RetrievalPriorityNetwork()

    output = model(

        retrieval_tokens

    )

    print("----------------------------------")
    print("Refined Tokens")
    print(output["refined_tokens"].shape)

    print("----------------------------------")
    print("Priority Score")
    print(output["priority_score"].shape)

    print("----------------------------------")
    print("Ranking")
    print(output["ranking"].shape)

    print("----------------------------------")
    print("Sorted Priority Scores")
    print(output["sorted_score"].shape)

    print("----------------------------------")
    print("Attention Map")
    print(output["attention"].shape)

--------------------------------------
Cost Score
torch.Size([2, 30, 1])

--------------------------------------
Retrieval Time
torch.Size([2, 30, 1])

--------------------------------------
Efficiency
torch.Size([2, 30, 1])

--------------------------------------
Optimized Ranking
torch.Size([2, 30])

--------------------------------------
Sorted Efficiency
torch.Size([2, 30])

# ============================================================
# PART 5D
# Adaptive Retrieval Decision Network (ARD-Net)
# Decision Transformer & Final Retrieval Policy
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Decision Transformer
# ============================================================

class DecisionTransformer(nn.Module):

    def __init__(
            self,
            embed_dim=256,
            num_heads=8,
            num_layers=4,
            dropout=0.1):

        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(

            d_model=embed_dim,

            nhead=num_heads,

            dim_feedforward=512,

            dropout=dropout,

            batch_first=True,

            activation="gelu"

        )

        self.transformer = nn.TransformerEncoder(

            encoder_layer,

            num_layers=num_layers

        )

    def forward(self,x):

        return self.transformer(x)


# ============================================================
# Retrieval Policy Network
# ============================================================

class RetrievalPolicyNetwork(nn.Module):

    def __init__(self):

        super().__init__()

        self.policy = nn.Sequential(

            nn.Linear(256+2,256),

            nn.GELU(),

            nn.Dropout(0.1),

            nn.Linear(256,128),

            nn.GELU(),

            nn.Linear(128,64),

            nn.GELU(),

            nn.Linear(64,1),

            nn.Sigmoid()

        )

    def forward(

            self,

            feature,

            priority,

            cost):

        x = torch.cat(

            [

                feature,

                priority,

                cost

            ],

            dim=-1

        )

        return self.policy(x)


# ============================================================
# Retrieval Decision
# ============================================================

class RetrievalDecision(nn.Module):

    def forward(

            self,

            policy_score):

        decision = (policy_score > 0.5).float()

        return decision


# ============================================================
# Retrieval Sequence
# ============================================================

class RetrievalSequence(nn.Module):

    def forward(

            self,

            policy_score):

        score = policy_score.squeeze(-1)

        sequence = torch.argsort(

            score,

            dim=1,

            descending=True

        )

        sorted_score,_ = torch.sort(

            score,

            dim=1,

            descending=True

        )

        return sequence,sorted_score


# ============================================================
# Complete ARD-Net
# ============================================================

class ARDNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.transformer = DecisionTransformer()

        self.policy = RetrievalPolicyNetwork()

        self.sequence = RetrievalSequence()

        self.decision = RetrievalDecision()

    def forward(

            self,

            retrieval_tokens,

            priority_score,

            cost_score):

        # --------------------------------------
        # Decision Transformer
        # --------------------------------------

        transformer_feature = self.transformer(

            retrieval_tokens

        )

        # --------------------------------------
        # Policy Score
        # --------------------------------------

        policy_score = self.policy(

            transformer_feature,

            priority_score,

            cost_score

        )

        # --------------------------------------
        # Retrieval Decision
        # --------------------------------------

        decision = self.decision(

            policy_score

        )

        # --------------------------------------
        # Retrieval Order
        # --------------------------------------

        sequence,sorted_score = self.sequence(

            policy_score

        )

        return{

            "transformer_feature":transformer_feature,

            "policy_score":policy_score,

            "retrieval_decision":decision,

            "retrieval_sequence":sequence,

            "sorted_score":sorted_score

        }


# ============================================================
# Testing
# ============================================================

if __name__=="__main__":

    B = 2
    N = 30

    retrieval_tokens = torch.randn(

        B,

        N,

        256

    )

    priority_score = torch.rand(

        B,

        N,

        1

    )

    cost_score = torch.rand(

        B,

        N,

        1

    )

    model = ARDNet()

    output = model(

        retrieval_tokens,

        priority_score,

        cost_score

    )

    print("--------------------------------------")

    print("Transformer Feature")

    print(output["transformer_feature"].shape)

    print("--------------------------------------")

    print("Policy Score")

    print(output["policy_score"].shape)

    print("--------------------------------------")

    print("Retrieval Decision")

    print(output["retrieval_decision"].shape)

    print("--------------------------------------")

    print("Retrieval Sequence")

    print(output["retrieval_sequence"].shape)

    print("--------------------------------------")

    print("Sorted Score")

    print(output["sorted_score"].shape)
# ============================================================
# PART 6A
# Complete GISIRF Framework
# ============================================================

import torch
import torch.nn as nn


class GISIRF(nn.Module):

    def __init__(self,

                 detector,

                 graph_constructor,

                 graph_encoder,

                 graph_reasoning,

                 context_module,

                 occlusion_module,

                 accessibility_module,

                 calnet,

                 retrieval_token,

                 retrieval_priority,

                 retrieval_cost,

                 ardnet):

        super().__init__()

        # -----------------------------
        # ATPM
        # -----------------------------

        self.detector = detector

        # -----------------------------
        # ASRG-Net
        # -----------------------------

        self.graph_constructor = graph_constructor

        self.graph_encoder = graph_encoder

        self.graph_reasoning = graph_reasoning

        # -----------------------------
        # CAL-Net
        # -----------------------------

        self.context_module = context_module

        self.occlusion_module = occlusion_module

        self.accessibility_module = accessibility_module

        self.calnet = calnet

        # -----------------------------
        # ARD-Net
        # -----------------------------

        self.retrieval_token = retrieval_token

        self.retrieval_priority = retrieval_priority

        self.retrieval_cost = retrieval_cost

        self.ardnet = ardnet


    def forward(self,image):

        # ===================================================
        # ATPM
        # ===================================================

        detector_output = self.detector(image)

        bbox = detector_output["bbox"]

        # ===================================================
        # ASRG-Net
        # ===================================================

        graph = self.graph_constructor(bbox)

        graph_feature,_ = self.graph_encoder(

            graph["node_embedding"],

            graph["neighbor_index"]

        )

        reasoning = self.graph_reasoning(graph_feature)

        scene_feature = reasoning["graph_feature"]

        # ===================================================
        # CAL-Net
        # ===================================================

        context = self.context_module(scene_feature)

        occlusion = self.occlusion_module(

            context["context_feature"]

        )

        accessibility = self.accessibility_module(

            occlusion["feature"],

            occlusion["visibility_score"],

            occlusion["occlusion_score"]

        )

        cal = self.calnet(

            context["context_feature"],

            occlusion["feature"],

            accessibility["priority_feature"]

        )

        # ===================================================
        # ARD-Net
        # ===================================================

        token = self.retrieval_token(

            cal["retrieval_embedding"]

        )

        priority = self.retrieval_priority(

            token

        )

        cost = self.retrieval_cost(

            priority["refined_tokens"],

            priority["priority_score"]

        )

        decision = self.ardnet(

            token,

            priority["priority_score"],

            cost["cost_score"]

        )

        return {

            # ATPM

            "detection": detector_output,

            # ASRG

            "graph": graph,

            "scene_feature": scene_feature,

            # CAL

            "context": context,

            "occlusion": occlusion,

            "accessibility": accessibility,

            "calnet": cal,

            # ARD

            "priority": priority,

            "cost": cost,

            "decision": decision

        }


# ============================================================
# Example
# ============================================================

if __name__ == "__main__":

    print("GISIRF Model Created Successfully.")

    print()

    print("Pipeline")

    print("-----------------------------")

    print("Image")

    print(" ↓ ")

    print("ATPM")

    print(" ↓ ")

    print("ASRG-Net")

    print(" ↓ ")

    print("CAL-Net")

    print(" ↓ ")

    print("ARD-Net")

    print(" ↓ ")

    print("Final Retrieval Decision")

# ============================================================
# PART 6B
# Composite Loss Function for GISIRF
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Graph Consistency Loss
# ============================================================

class GraphConsistencyLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, graph_feature):

        """
        graph_feature

        Shape

        (B,N,256)
        """

        smoothness = torch.mean(

            (graph_feature[:,1:] - graph_feature[:,:-1]) ** 2

        )

        return smoothness


# ============================================================
# Accessibility Loss
# ============================================================

class AccessibilityLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.bce = nn.BCELoss()

    def forward(

        self,

        prediction,

        target

    ):

        return self.bce(

            prediction,

            target

        )


# ============================================================
# Retrieval Priority Loss
# ============================================================

class RetrievalPriorityLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.mse = nn.MSELoss()

    def forward(

        self,

        prediction,

        target

    ):

        return self.mse(

            prediction,

            target

        )


# ============================================================
# Retrieval Cost Loss
# ============================================================

class RetrievalCostLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.l1 = nn.L1Loss()

    def forward(

        self,

        prediction,

        target

    ):

        return self.l1(

            prediction,

            target

        )


# ============================================================
# Retrieval Decision Loss
# ============================================================

class RetrievalDecisionLoss(nn.Module):

    def __init__(self):

        super().__init__()

        self.bce = nn.BCELoss()

    def forward(

        self,

        prediction,

        target

    ):

        return self.bce(

            prediction,

            target

        )


# ============================================================
# Complete GISIRF Loss
# ============================================================

class GISIRFLoss(nn.Module):

    def __init__(

        self,

        detection_loss,

        lambda_detection=1.0,

        lambda_graph=0.5,

        lambda_accessibility=1.0,

        lambda_priority=0.5,

        lambda_cost=0.5,

        lambda_decision=1.0

    ):

        super().__init__()

        self.detection_loss = detection_loss

        self.graph_loss = GraphConsistencyLoss()

        self.accessibility_loss = AccessibilityLoss()

        self.priority_loss = RetrievalPriorityLoss()

        self.cost_loss = RetrievalCostLoss()

        self.decision_loss = RetrievalDecisionLoss()

        self.lambda_detection = lambda_detection

        self.lambda_graph = lambda_graph

        self.lambda_accessibility = lambda_accessibility

        self.lambda_priority = lambda_priority

        self.lambda_cost = lambda_cost

        self.lambda_decision = lambda_decision


    def forward(

        self,

        output,

        target

    ):

        # ====================================================
        # Detection Loss
        # ====================================================

        det = self.detection_loss(

            output["detection"],

            target["detection"]

        )["total_loss"]

        # ====================================================
        # Graph Loss
        # ====================================================

        graph = self.graph_loss(

            output["scene_feature"]

        )

        # ====================================================
        # Accessibility Loss
        # ====================================================

        access = self.accessibility_loss(

            output["calnet"]["accessibility_score"],

            target["accessibility"]

        )

        # ====================================================
        # Priority Loss
        # ====================================================

        priority = self.priority_loss(

            output["priority"]["priority_score"],

            target["priority"]

        )

        # ====================================================
        # Retrieval Cost Loss
        # ====================================================

        cost = self.cost_loss(

            output["cost"]["cost_score"],

            target["cost"]

        )

        # ====================================================
        # Retrieval Decision Loss
        # ====================================================

        decision = self.decision_loss(

            output["decision"]["policy_score"],

            target["decision"]

        )

        # ====================================================
        # Total Loss
        # ====================================================

        total_loss = (

            self.lambda_detection * det +

            self.lambda_graph * graph +

            self.lambda_accessibility * access +

            self.lambda_priority * priority +

            self.lambda_cost * cost +

            self.lambda_decision * decision

        )

        return {

            "total_loss": total_loss,

            "detection_loss": det,

            "graph_loss": graph,

            "accessibility_loss": access,

            "priority_loss": priority,

            "cost_loss": cost,

            "decision_loss": decision

        }


# ============================================================
# Testing
# ============================================================

if __name__ == "__main__":

    class DummyDetectionLoss(nn.Module):

        def forward(self, prediction, target):

            return {

                "total_loss": torch.tensor(1.20)

            }

    criterion = GISIRFLoss(

        detection_loss=DummyDetectionLoss()

    )

    output = {

        "detection": {},

        "scene_feature": torch.rand(2,30,256),

        "calnet": {

            "accessibility_score": torch.rand(2,30,1)

        },

        "priority": {

            "priority_score": torch.rand(2,30,1)

        },

        "cost": {

            "cost_score": torch.rand(2,30,1)

        },

        "decision": {

            "policy_score": torch.rand(2,30,1)

        }

    }

    target = {

        "detection": {},

        "accessibility": torch.rand(2,30,1),

        "priority": torch.rand(2,30,1),

        "cost": torch.rand(2,30,1),

        "decision": torch.rand(2,30,1)

    }

    loss = criterion(

        output,

        target

    )

    print("--------------------------------------")

    for k,v in loss.items():

        print(f"{k:25s}: {v.item():.4f}")
# ============================================================
# PART 6C
# End-to-End Training Loop
# ============================================================

import os
import torch
from tqdm import tqdm

# ============================================================
# Optimizer
# ============================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=1e-4,

    weight_decay=1e-4

)

# ============================================================
# Learning Rate Scheduler
# ============================================================

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

    optimizer,

    T_max=100,

    eta_min=1e-6

)

# ============================================================
# Device
# ============================================================

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else

    "cpu"

)

model = model.to(device)

criterion = criterion.to(device)

# ============================================================
# Training Parameters
# ============================================================

NUM_EPOCHS = 100

SAVE_PATH = "best_GISIRF_model.pth"

best_loss = float("inf")

history = {

    "train_loss":[],

    "learning_rate":[]

}

# ============================================================
# Training Function
# ============================================================

def train_one_epoch(

        model,

        dataloader,

        criterion,

        optimizer,

        device):

    model.train()

    running_loss = 0.0

    progress = tqdm(

        dataloader,

        desc="Training",

        leave=False

    )

    for batch in progress:

        image = batch["image"].to(device)

        target = batch["target"]

        optimizer.zero_grad()

        # -----------------------------------------
        # Forward
        # -----------------------------------------

        output = model(

            image

        )

        # -----------------------------------------
        # Loss
        # -----------------------------------------

        loss_dict = criterion(

            output,

            target

        )

        loss = loss_dict["total_loss"]

        # -----------------------------------------
        # Backpropagation
        # -----------------------------------------

        loss.backward()

        torch.nn.utils.clip_grad_norm_(

            model.parameters(),

            max_norm=5.0

        )

        optimizer.step()

        running_loss += loss.item()

        progress.set_postfix(

            Loss=f"{loss.item():.4f}"

        )

    epoch_loss = running_loss / len(dataloader)

    return epoch_loss

# ============================================================
# Main Training Loop
# ============================================================

for epoch in range(NUM_EPOCHS):

    train_loss = train_one_epoch(

        model,

        train_loader,

        criterion,

        optimizer,

        device

    )

    scheduler.step()

    current_lr = optimizer.param_groups[0]["lr"]

    history["train_loss"].append(train_loss)

    history["learning_rate"].append(current_lr)

    print(

        f"Epoch [{epoch+1:03d}/{NUM_EPOCHS}]"

        f"  Loss : {train_loss:.4f}"

        f"  LR : {current_lr:.8f}"

    )

    # ----------------------------------------------------
    # Save Best Model
    # ----------------------------------------------------

    if train_loss < best_loss:

        best_loss = train_loss

        torch.save(

            {

                "epoch":epoch+1,

                "model_state_dict":model.state_dict(),

                "optimizer_state_dict":optimizer.state_dict(),

                "loss":best_loss

            },

            SAVE_PATH

        )

        print(

            "Best model saved."

        )

print("\n=====================================")
print("Training Completed Successfully")
print("=====================================")

print(f"Best Training Loss : {best_loss:.4f}")
print(f"Model Saved : {SAVE_PATH}")

# ============================================================
# PART 6D
# GISIRF Validation Loop
# ============================================================

import torch
import numpy as np
from tqdm import tqdm

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score


# ============================================================
# Validation Function
# ============================================================

def validate_one_epoch(

        model,

        dataloader,

        criterion,

        device

):

    model.eval()

    running_loss = 0

    y_true = []

    y_pred = []

    with torch.no_grad():

        progress = tqdm(

            dataloader,

            desc="Validation",

            leave=False

        )

        for batch in progress:

            # -----------------------------------
            # Images
            # -----------------------------------

            image = batch["image"].to(device)

            target = batch["target"]

            # -----------------------------------
            # Forward
            # -----------------------------------

            output = model(image)

            # -----------------------------------
            # Validation Loss
            # -----------------------------------

            loss_dict = criterion(

                output,

                target

            )

            loss = loss_dict["total_loss"]

            running_loss += loss.item()

            # -----------------------------------
            # Prediction
            # -----------------------------------

            prediction = (

                output["decision"]["policy_score"]

                >

                0.5

            ).float()

            gt = target["decision"]

            prediction = prediction.cpu().numpy().flatten()

            gt = gt.cpu().numpy().flatten()

            y_true.extend(gt)

            y_pred.extend(prediction)

    # ------------------------------------------
    # Metrics
    # ------------------------------------------

    validation_loss = running_loss / len(dataloader)

    accuracy = accuracy_score(

        y_true,

        y_pred

    )

    precision = precision_score(

        y_true,

        y_pred,

        zero_division=0

    )

    recall = recall_score(

        y_true,

        y_pred,

        zero_division=0

    )

    f1 = f1_score(

        y_true,

        y_pred,

        zero_division=0

    )

    return {

        "loss":validation_loss,

        "accuracy":accuracy,

        "precision":precision,

        "recall":recall,

        "f1":f1

    }


# ============================================================
# Validation During Training
# ============================================================

best_validation_loss = float("inf")

history["validation_loss"] = []

history["validation_accuracy"] = []

history["validation_precision"] = []

history["validation_recall"] = []

history["validation_f1"] = []


for epoch in range(NUM_EPOCHS):

    # -------------------------------------
    # Train
    # -------------------------------------

    train_loss = train_one_epoch(

        model,

        train_loader,

        criterion,

        optimizer,

        device

    )

    # -------------------------------------
    # Validation
    # -------------------------------------

    metrics = validate_one_epoch(

        model,

        validation_loader,

        criterion,

        device

    )

    scheduler.step()

    history["train_loss"].append(train_loss)

    history["validation_loss"].append(

        metrics["loss"]

    )

    history["validation_accuracy"].append(

        metrics["accuracy"]

    )

    history["validation_precision"].append(

        metrics["precision"]

    )

    history["validation_recall"].append(

        metrics["recall"]

    )

    history["validation_f1"].append(

        metrics["f1"]

    )

    print("="*70)

    print(

        f"Epoch {epoch+1:03d}/{NUM_EPOCHS}"

    )

    print("-"*70)

    print(

        f"Training Loss     : {train_loss:.4f}"

    )

    print(

        f"Validation Loss   : {metrics['loss']:.4f}"

    )

    print(

        f"Accuracy          : {metrics['accuracy']:.4f}"

    )

    print(

        f"Precision         : {metrics['precision']:.4f}"

    )

    print(

        f"Recall            : {metrics['recall']:.4f}"

    )

    print(

        f"F1 Score          : {metrics['f1']:.4f}"

    )

    print("="*70)

    # -------------------------------------
    # Save Best Model
    # -------------------------------------

    if metrics["loss"] < best_validation_loss:

        best_validation_loss = metrics["loss"]

        torch.save(

            {

                "epoch":epoch+1,

                "model_state_dict":model.state_dict(),

                "optimizer_state_dict":optimizer.state_dict(),

                "validation_loss":best_validation_loss

            },

            "best_GISIRF_validation_model.pth"

        )

        print("Best Validation Model Saved")


print()

print("==========================================")

print("Validation Finished Successfully")

print("==========================================")

print(

    f"Best Validation Loss : {best_validation_loss:.4f}"

)

# ============================================================
# PART 6E
# GISIRF Testing & Inference Pipeline
# ============================================================

import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


# ============================================================
# Device
# ============================================================

device = torch.device(

    "cuda"

    if torch.cuda.is_available()

    else

    "cpu"

)


# ============================================================
# Load Best Model
# ============================================================

CHECKPOINT = "best_GISIRF_validation_model.pth"

checkpoint = torch.load(

    CHECKPOINT,

    map_location=device

)

model.load_state_dict(

    checkpoint["model_state_dict"]

)

model.to(device)

model.eval()

print("---------------------------------------")
print("Best GISIRF Model Loaded")
print("---------------------------------------")


# ============================================================
# Testing Function
# ============================================================

def test_model(

        model,

        dataloader,

        device):

    model.eval()

    y_true = []

    y_pred = []

    probability = []

    retrieval_orders = []

    with torch.no_grad():

        progress = tqdm(

            dataloader,

            desc="Testing",

            leave=False

        )

        for batch in progress:

            images = batch["image"].to(device)

            target = batch["target"]["decision"]

            output = model(images)

            # ------------------------------------
            # Prediction
            # ------------------------------------

            score = output["decision"]["policy_score"]

            prediction = (score > 0.5).float()

            # ------------------------------------
            # Retrieval Sequence
            # ------------------------------------

            sequence = output["decision"]["retrieval_sequence"]

            retrieval_orders.extend(

                sequence.cpu().numpy()

            )

            y_true.extend(

                target.cpu().numpy().flatten()

            )

            y_pred.extend(

                prediction.cpu().numpy().flatten()

            )

            probability.extend(

                score.cpu().numpy().flatten()

            )

    return (

        np.array(y_true),

        np.array(y_pred),

        np.array(probability),

        retrieval_orders

    )


# ============================================================
# Run Testing
# ============================================================

y_true, y_pred, probability, retrieval_orders = test_model(

    model,

    test_loader,

    device

)


# ============================================================
# Performance Metrics
# ============================================================

accuracy = accuracy_score(

    y_true,

    y_pred

)

precision = precision_score(

    y_true,

    y_pred,

    zero_division=0

)

recall = recall_score(

    y_true,

    y_pred,

    zero_division=0

)

f1 = f1_score(

    y_true,

    y_pred,

    zero_division=0

)

cm = confusion_matrix(

    y_true,

    y_pred

)

report = classification_report(

    y_true,

    y_pred,

    digits=4

)


# ============================================================
# Print Results
# ============================================================

print()

print("="*60)

print("GISIRF TEST RESULTS")

print("="*60)

print(f"Accuracy  : {accuracy:.4f}")

print(f"Precision : {precision:.4f}")

print(f"Recall    : {recall:.4f}")

print(f"F1 Score  : {f1:.4f}")

print("="*60)

print()

print("Confusion Matrix")

print(cm)

print()

print("Classification Report")

print(report)


# ============================================================
# Save Prediction Results
# ============================================================

results = pd.DataFrame({

    "GroundTruth": y_true,

    "Prediction": y_pred,

    "Probability": probability

})

results.to_excel(

    "GISIRF_Test_Predictions.xlsx",

    index=False

)


# ============================================================
# Save Retrieval Sequence
# ============================================================

retrieval_df = pd.DataFrame(

    retrieval_orders

)

retrieval_df.to_excel(

    "GISIRF_Retrieval_Sequence.xlsx",

    index=False

)


print()

print("---------------------------------------")

print("Prediction File Saved")

print("GISIRF_Test_Predictions.xlsx")

print()

print("Retrieval Sequence Saved")

print("GISIRF_Retrieval_Sequence.xlsx")

print("---------------------------------------")
