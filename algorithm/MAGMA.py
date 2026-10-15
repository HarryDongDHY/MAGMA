from algorithm.Base import BaseServer, BaseClient
import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import GCNConv
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Data
from torch_geometric.utils import to_dense_adj, add_self_loops, dense_to_sparse, coalesce
from utils.utils import *
import random

class MAGMAServer(BaseServer):
    def __init__(self, args, clients, model, data, logger):
        super(MAGMAServer, self).__init__(args, clients, model, data, logger)
        self.args = args
        self.device = torch.device("cuda:" + str(args.device_id) if torch.cuda.is_available() else "cpu")
        self.feature_dim = self.data.x.shape[-1]
        self.num_classes= args.num_classes
        self.noise_dim = args.noise_dim
  
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01, weight_decay=args.weight_decay)
        self.M = args.M
       
        self.T_G = max(args.T_G * 5, 50) 

    def aggregate(self):
        print('---------------------------')
        print('State-of-the-Art Strategy: Global Pseudo-Dataset Mixing (Enhanced)...')
        
        # --- 阶段一：收集 ---
        global_pseudo_dataset = []
        
        print('Collecting knowledge from all clients...')
        with torch.no_grad():
            for i, cid in enumerate(self.sampled_clients):
                num_gen = int(self.clients[cid].data.x.shape[0])
                generator = self.clients[cid].generator
                
                for _ in range(self.M):
                    z_noise = torch.randn((num_gen, self.noise_dim), device=self.device).float()
                    y_noise = gen_y_noise(num_gen, self.num_classes, self.device)
                    node_logits = generator(z_noise, y_noise)
                    
                    node_norm = F.normalize(node_logits, p=2, dim=1)
                    adj_logits = torch.mm(node_norm, node_norm.t())
                    
                    pseudo_graph = construct_graph(node_logits, adj_logits, k=8).to(self.device)
                    global_pseudo_dataset.append((pseudo_graph, y_noise))

        print(f'Constructed global dataset with {len(global_pseudo_dataset)} graphs. Starting deep training...')
        
        self.model.train()
        self.model = self.model.to(self.device)
        
        for epoch in range(self.T_G):
            random.shuffle(global_pseudo_dataset)
            
            epoch_loss = 0
            for pseudo_graph, y_target in global_pseudo_dataset:
                self.optimizer.zero_grad()
                
                _, out = self.model(pseudo_graph)
                loss = F.nll_loss(out, y_target)
                
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                print(f'Global Epoch {epoch+1}/{self.T_G}, Avg Loss: {epoch_loss / len(global_pseudo_dataset):.4f}')


class MAGMAClient(BaseClient):
    def __init__(self, args, model, data):
        super(MAGMAClient, self).__init__(args, model, data)
        self.device = torch.device("cuda:" + str(args.device_id) if torch.cuda.is_available() else "cpu")
        self.feature_dim = self.data.x.shape[-1]
        self.num_classes= args.num_classes
        self.noise_dim = args.noise_dim
        
        self.lambda_stat = 1.0
        self.lambda_struct = 0.5

        self.generator = Generator(noise_dim=self.noise_dim,
                                   input_dim=self.feature_dim,
                                   output_dim=self.num_classes,
                                   dropout=0.2).to(self.device)
        self.optimizer = torch.optim.Adam(self.generator.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        self.lambda_d = args.lambda_d
        self.lambda_f = args.lambda_f

    def train(self):
        self.optimizer.zero_grad()
        num_gen = self.data.x.shape[0]

        self.z_noise = torch.randn((num_gen, self.noise_dim), device=self.device).float()
        
        node_logits = self.generator(self.z_noise, self.data.y)
        
        node_norm = F.normalize(node_logits, p=2, dim=1)
        adj_logits = torch.mm(node_norm, node_norm.t()) 
        pseudo_graph = construct_graph(node_logits, adj_logits, k=5)
        
        A_ori = to_dense_adj(edge_index=self.data.edge_index, max_num_nodes=num_gen).squeeze(0).to(self.device)
        A_new = to_dense_adj(edge_index=pseudo_graph.edge_index, max_num_nodes=num_gen).squeeze(0)
        
        loss_feat = feature_loss(pseudo_graph.x[self.data.train_mask], 
                                 self.data.x[self.data.train_mask], 
                                 lambda_d=self.lambda_d)
        
        loss_fgw = gw_distance_loss(A_ori[self.data.train_mask][:, self.data.train_mask],
                                    A_new[self.data.train_mask][:, self.data.train_mask],
                                    self.data.x[self.data.train_mask],
                                    pseudo_graph.x[self.data.train_mask], self.device)
        
        mask = self.data.train_mask
        
 
        if mask.sum() > 1:
            real_x = self.data.x[mask]
            fake_x = node_logits[mask]
            
            loss_mean = F.mse_loss(real_x.mean(dim=0), fake_x.mean(dim=0))
            loss_std = F.mse_loss(real_x.std(dim=0), fake_x.std(dim=0))
            
            loss_stat = loss_mean + loss_std
        else:
            loss_stat = 0.0

        if mask.sum() > 0:
            adj_pred = adj_logits[mask][:, mask]
            adj_target = A_ori[mask][:, mask]
            
            pos_weight = torch.tensor([5.0]).to(self.device)
            loss_struct = F.binary_cross_entropy_with_logits(
                adj_pred * 5.0, 
                adj_target, 
                pos_weight=pos_weight
            )
        else:
            loss_struct = 0.0

        loss = loss_feat + self.lambda_f * loss_fgw + self.lambda_stat * loss_stat + self.lambda_struct * loss_struct
        
        loss.backward()
        self.optimizer.step()
        return loss.item()