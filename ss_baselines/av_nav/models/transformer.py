import copy
from typing import Optional, List
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, Tensor
import ss_baselines.av_nav.models.configs as configs
from torch.nn.functional import _pair
from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn import Flatten
from ss_baselines.av_nav.models.modeling_resnet import ResNetV2

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CONFIGS = {
    'ViT-B_16': configs.get_b16_config(),
    'ViT-B_32': configs.get_b32_config(),
    'ViT-L_16': configs.get_l16_config(),
    'ViT-L_32': configs.get_l32_config(),
    'ViT-H_14': configs.get_h14_config(),
    'R50-ViT-B_16': configs.get_r50_b16_config(),
    'testing': configs.get_testing(),
}


class Embeddings(nn.Module):
    """Construct the embeddings from patch, position embeddings.
    """

    def __init__(self, config):
        super(Embeddings, self).__init__()

        self.hybrid = None
        in_channels = 1
        img_size = 128
        img_size = _pair(img_size)

        if config.patches.get("grid") is not None:
            grid_size = config.patches["grid"]
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            n_patches = (img_size[0] // 16) * (img_size[1] // 16)
            self.hybrid = True
        else:
            patch_size = _pair(config.patches["size"])
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
            self.hybrid = False

        if self.hybrid:
            self.hybrid_model = ResNetV2(block_units=config.resnet.num_layers,
                                         width_factor=config.resnet.width_factor)
            in_channels = self.hybrid_model.width * 16
        self.patch_embeddings = Conv2d(in_channels=in_channels,
                                       out_channels=config.hidden_size,
                                       kernel_size=patch_size,
                                       stride=patch_size)
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, config.hidden_size))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

        self.dropout = Dropout(config.transformer["dropout_rate"])

    def forward(self, x):

        B = x.shape[0]

        if self.hybrid:
            x = self.hybrid_model(x)
        x = self.patch_embeddings(x)  # Conv2d: Conv2d(3, 256, kernel_size=(16, 16), stride=(16, 16))

        x = x.flatten(2)

        x = x.transpose(-1, -2)

        embeddings = x + self.position_embeddings

        embeddings = self.dropout(embeddings)

        return embeddings


class Embedding(nn.Module):
    """Construct the embeddings from patch, position embeddings.
    """

    def __init__(self, config):
        super(Embedding, self).__init__()

        self.hybrid = None
        in_channels = 1
        img_size = 64
        img_size = (64, 48)

        if config.patches.get("grid") is not None:
            grid_size = config.patches["grid"]
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            n_patches = (img_size[0] // 16) * (img_size[1] // 16)
            self.hybrid = True
        else:
            patch_size = _pair(config.patches["size"])
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
            self.hybrid = False

        if self.hybrid:
            self.hybrid_model = ResNetV2(block_units=config.resnet.num_layers,
                                         width_factor=config.resnet.width_factor)
            in_channels = self.hybrid_model.width * 16
        self.patch_embeddings = Conv2d(in_channels=in_channels,
                                       out_channels=config.hidden_size,
                                       kernel_size=patch_size,
                                       stride=patch_size)
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patches, config.hidden_size))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

        self.dropout = Dropout(config.transformer["dropout_rate"])

    def forward(self, x):

        B = x.shape[0]

        if self.hybrid:
            x = self.hybrid_model(x)
        x = self.patch_embeddings(x)  # Conv2d: Conv2d(3, 256, kernel_size=(16, 16), stride=(16, 16))

        x = x.flatten(2)

        x = x.transpose(-1, -2)

        embeddings = x + self.position_embeddings

        embeddings = self.dropout(embeddings)

        return embeddings


class Embedding(nn.Module):
    """Construct the embeddings from patch, position embeddings.
    """

    def __init__(self, config):
        super(Embedding, self).__init__()

        self.hybrid = None
        in_channels = 2
        img_size = 64
        img_size = (64, 64)

        if config.patches.get("grid") is not None:
            grid_size = config.patches["grid"]
            patch_size = (img_size[0] // 16 // grid_size[0], img_size[1] // 16 // grid_size[1])
            n_patches = (img_size[0] // 16) * (img_size[1] // 16)
            self.hybrid = True
        else:
            patch_size = _pair(config.patches["size"])
            n_patches = (img_size[0] // patch_size[0]) * (img_size[1] // patch_size[1])
            self.hybrid = False

        if self.hybrid:
            self.hybrid_model = ResNetV2(block_units=config.resnet.num_layers,
                                         width_factor=config.resnet.width_factor)
            in_channels = self.hybrid_model.width * 16
        self.patch_embeddings = Conv2d(in_channels=in_channels,
                                       out_channels=config.hidden_size,
                                       kernel_size=patch_size,
                                       stride=patch_size)
        # self.position_embeddings = nn.Parameter(torch.zeros(2, n_patches, config.hidden_size))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.hidden_size))

        self.dropout = Dropout(config.transformer["dropout_rate"])

    def forward(self, x):

        B = x.shape[0]

        if self.hybrid:
            x = self.hybrid_model(x)
        x = self.patch_embeddings(x)  # Conv2d: Conv2d(3, 256, kernel_size=(16, 16), stride=(16, 16))

        x = x.flatten(2)

        x = x.transpose(-1, -2)

        # embeddings = x + self.position_embeddings

        embeddings = self.dropout(x)

        return embeddings


class TensorTransformer(nn.Module):
    def __init__(self):
        super(TensorTransformer, self).__init__()
        # 定义一个线性层，输入特征数为512，输出特征数为256
        self.linear = nn.Linear(512, 256)
        self.norm = nn.LayerNorm(normalized_shape=256)
        self.dropout = nn.Dropout(0.02)

    def forward(self, x):
        # 应用线性层
        x = self.linear(x)
        x = self.dropout(x)
        x = self.norm(x)

        return x


class LinearTransform(nn.Module):
    def __init__(self, in_features, out_features):
        super(LinearTransform, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        # self.norm = nn.LayerNorm(normalized_shape=1024)
        # self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # x.shape is [batch_size, channels, width]
        batch_size, channels, width = x.shape
        # 展平除了batch_size之外的所有维度
        x = x.reshape(batch_size, -1)
        # 应用线性层
        # x = self.linear(x)
        # x = self.dropout(x)
        # x = self.norm(x)
        return x


class Transformer(nn.Module):  # 定义一个transfermer模型

    def __init__(self, d_model=256, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False):
        # d_model模型的嵌入维度，模型的输入和输出都将被映射到这个维度
        # nhead是多头注意力的头数，注意力机制多头
        # num_encoder_layers是编码器的层数，每层都包含一个子注意力模块和前馈网络
        # 解码器类似，每层都包含一个子注意力模块和前馈神经网络，还有一个激活函数，线性变换
        # dim——forward这是前馈神经网络的输出维度Transformer中的每个前馈网络都是一个简单的线性变换，后跟一个激活函数，然后再跟一个线性变换
        # Dropout是一种正则化技术，用于防止过拟合，通过在训练过程中随机丢弃一些神经元的输出来实现。
        # 默认情况下，使用的是ReLU激活函数，但也可以是其他激活函数，如GELU（Gaussian Error Linear Unit）或GLU（Gated Linear Unit）。
        # 归一化（Layer Normalization）是在每个子层（自注意力或前馈网络）之前还是之后应用。如果设置为True，则归一化在每个子层之前应用；如果为False，则在每个子层之后应用。
        # return_intermediate_dec 参数控制解码器是否返回所有中间层的输出。如果设置为True，则解码器将返回一个包含所有层输出的列表；如果为False，则只返回最后一层的输出。

        # 初始化函数
        super().__init__()
        # 调用父类的构造函数
        # 创建编码器实例

        self.config = CONFIGS['ViT-B_16']
        self.embeddings = Embeddings(self.config)  # bs*1*128*128
        self.embedding = Embedding(self.config)

        # self.linear_layer=FullyConnectedNet2()
        self.linear_layer = nn.Linear(1536, 1024)

        # 保留模型的维度和头数
        self.d_model = d_model
        self.nhead = nhead

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(normalized_shape=256) if normalize_before else None
        self.encoder1 = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        self.encoder2 = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        # 创建一个transfermer柏宁玛琪
        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(normalized_shape=256)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        # 初始化模型参数
        self._reset_parameters()
        self.trans1 = TensorTransformer()

        self.trans2 = LinearTransform(16 * 256, 1024)

    def transform_tensor(self, input_tensor):
        assert input_tensor.size(1) == 512, "Input tensor's second dimension must be 512"

        # 定义一个线性层，将输入从 512 维度映射到 256 维度
        # 注意：这里我们不需要指定批量大小，因为线性层会自动处理任何批量大小
        linear_layer = nn.Linear(in_features=512, out_features=256)

        # 应用线性层
        output_tensor = linear_layer(input_tensor)

        return output_tensor

    def _reset_parameters(self):
        # 初始化模型参数
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, visual, audio):
        # flatten NxCxHxW to HWxNxC
        # 前馈传播函数

        visual = torch.tensor(visual)
        bs = visual.size(0)
        # print(visual.shape)
        audio = torch.tensor(audio)
        # print(audio.shape)
        # print(audio.shape)

        visual = self.embeddings(visual)  # bs*1*128*128之后，bs*64*256
        # 第二维度之后进行flatten，然后调整
        # 将输入数据扁平化并置换维度
        visual = visual.permute(1, 0, 2)  # 64*bs*256
        # print(visual.shape)

        #
        pos_embed = torch.zeros(64, bs, 256)
        pos_embed = pos_embed.to(device)
        # 位置编码也进行扁平化，置换维度
        # cropped_audio = audio[:, :, :64, :26]  # 裁剪第三个和第四个维度
        # audio = torch.zeros((audio.size(0), audio.size(1), 64, 32), device=audio.device)
        # 创建一个全0张量
        # audio[:, :, :, :26] = cropped_audio[:, :, :, :]  # 将裁剪后的数据复制到新张量的对应位置
        # 此时 audio 就是转换后的 bs*2*64*32 张量
        # 此时 padded_tensor 就是转换后的 10x2x64x32 张量
        audio_copy = audio.clone()
        audio = torch.cat((audio, audio_copy), dim=3)
        # print(audio.shape)
        start_x = 1
        end_x = start_x + 64
        start_y = 1
        end_y = start_y + 48
        audio = audio[:, :, start_x:end_x, start_y:end_y]

        # print(audio.shape)
        # audio = self.trans1(audio)#对位置编码，[height*width, batch_size, channels]
        audio = self.embedding(audio)
        # audio = audio.unsqueeze(1)#bs*1*256
        # 1*256*1
        # 位置编码也进行扁平化，置换维度
        # 第一个维度改为20*bs*256
        # print(audio.shape)

        audio = audio.permute(1, 0, 2)  # .repeat(4, 1, 1)#q向量填充一个维度改成bs
        # 第一个维度改为20*bs*256
        mask = torch.zeros((bs, 64))
        mask = mask.to(device)

        # 创建一个全0的tgt张量
        # print(tgt.shape)
        memory1 = self.encoder1(visual, src_key_padding_mask=mask, pos=pos_embed)
        memory2 = self.encoder2(audio, src_key_padding_mask=mask, pos=pos_embed)
        #
        # 为memory或encoder_output，它包含了输入序列的编码表示。src_key_padding_mask是一个掩码，用于告诉模型哪些位置是填充的（即不应该被模型考虑的），pos是位置编码，用于给模型提供序列中单词的位置信息

        memory = torch.cat((memory1, memory2, memory2), dim=0)

        # print(memory.shape)#68*10*256
        # 通过解码器传递数据
        query_embed = torch.zeros((4, bs, 256))
        query_embed = query_embed.to(device)
        # 改成声音，保证声音完整性
        # 查询嵌入进行拓展
        # print(query_embed.shape)
        # bs = query_embed.size(0)

        # query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
        # 创建形状为 bs x 64 的全0矩阵

        # 用声音询问
        tgt = query_embed
        hs = self.decoder(tgt, memory, memory_key_padding_mask=mask,
                          pos=pos_embed, query_pos=query_embed)
        # print("Decoder 结构:\n", self.decoder)

        hs = hs.squeeze(0)
        hs = hs.permute(1, 0, 2)
        # print(hs)
        # print(hs.shape)

        hs = self.trans2(hs)

        return hs

        # 返回编码器和解码器的输出,hs的值6*bs*256


class TransformerEncoder(nn.Module):
    # 定义一个编码器，表示一个
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        # encoder_layer参数是一个编码器层的实例
        # 多个编码器层副本，num_layers指定了编码器层的数量
        self.num_layers = num_layers
        self.norm = norm
        # 保存归一化层，如果有的话

    def forward(self, src,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        # self允许类的属性和方法
        # src输入的数据，通常是一系列序列化

        # src是输入的数据
        output = src
        # 定义前向传播过程
        # 初始化输出为输入源数据

        for layer in self.layers:
            # 遍历所有的层，内部循环，每一层处理完给output
            output = layer(output, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos)
        # pos可选的位置编码，用于给模型提供序列中单词的位置信息

        if self.norm is not None:
            # 是否存在归一化层
            output = self.norm(output)

        return output
        # 返回编码器输出


class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        # memory是上下文信息，tgt_mask是一个掩码，用于指示那部分是有效，那部分是填充

        # 前向传播函数
        output = tgt

        intermediate = []  # 中间层

        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            # 在循环内部，每一层都会处理output和memory，并且可能会更新它们。每一层都会接收当前的output和memory作为输入，并且可能还会接收掩码、位置编码等。每一层处理完毕后，会将结果赋值回output，这样下一层就可以在上一层的基础上继续处理。
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:  # 如果存在归一化，通过归一化层
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output.unsqueeze(0)


class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model=256, nhead=8, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim=256, num_heads=nhead, dropout=dropout)
        # Implementation of Feedforward model

        self.linear1 = nn.Linear(in_features=256, out_features=dim_feedforward)  # 输入从d_model维度映射到dim_feedforward维度
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(in_features=dim_feedforward, out_features=256)

        self.norm1 = nn.LayerNorm(normalized_shape=256)
        self.norm2 = nn.LayerNorm(normalized_shape=256)
        # 分别定义了两个dropout层，用于在自注意力层和前馈网络的输出上应用dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)

        self.normalize_before = normalize_before
        # 定义在每个子层前执行还是后执行

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None):
        # 掩码、填充掩码、位置掩码
        q = k = src  # 只有K和Q 加入了位置编码；并没有对V做？
        # print(q.shape)
        src2 = self.self_attn(q, k, value=src)[
            0]  # 两个返回值：自注意力层的输出，自注意力权重；只需要第一个, attn_mask=src_mask,key_padding_mask=src_key_padding_mask
        # 执行自注意力操作。self.self_attn是自注意力层，它接受查询（Q）、键（K）、值（V）以及掩码参数，并返回自注意力层的输出和自注意力权重。这里只取输出的第一个返回值，即自注意力层的输出。
        # print(src2.shape)
        src = src + self.dropout1(src2)  # 实现残差链接
        src = self.norm1(src)
        # 代码对残差链接的结果进行归一化
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        # print(src2.shape)
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        # print(src.shape)
        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = src2
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class TransformerDecoderLayer(nn.Module):

    def __init__(self, d_model=256, nhead=8, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim=256, num_heads=nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(embed_dim=256, num_heads=nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(in_features=256, out_features=dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(in_features=dim_feedforward, out_features=256)

        self.norm1 = nn.LayerNorm(normalized_shape=256)
        self.norm2 = nn.LayerNorm(normalized_shape=256)
        self.norm3 = nn.LayerNorm(normalized_shape=256)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
        q = k = tgt
        # print(q.shape)
        tgt2 = self.self_attn(q, k, value=tgt)[0]
        # , attn_mask=tgt_mask,key_padding_mask=tgt_key_padding_mask
        # print(tgt2.shape)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        # print(memory.shape)
        tgt2 = self.multihead_attn(query=tgt,
                                   key=memory,
                                   value=memory)[0]
        # print(tgt2.shape)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        # print(tgt2.shape)
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        # print(tgt.shape)
        return tgt

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=query_pos,
                                   key=memory,
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)


def _get_clones(module, N):
    # 船舰模块的多个副本
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_transformer(args):
    # 根据参数创建transfermer模型
    return Transformer(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
    )


def to_device(tensor_dict, device):
    return {k: v.to(device) for k, v in tensor_dict.items()}


# 根据字符串返回激活函数
def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")


