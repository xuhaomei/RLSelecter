import torch

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX
from llava.model.llava_arch import unpad_image
from llava.mm_utils import get_anyres_image_grid_shape
from .utils import gumbel_top_k, bernoulli_sample, multinomial_sample, gumbel_top_k_strict

def _normalize_token_scores(scores, norm_type):
    if norm_type is None or norm_type == "none":
        return scores
    if norm_type == "zscore":
        mean = scores.mean(dim=1, keepdim=True)
        std = scores.std(dim=1, keepdim=True).clamp_min(1e-6)
        return (scores - mean) / std
    if norm_type == "minmax":
        score_min = scores.min(dim=1, keepdim=True).values
        score_max = scores.max(dim=1, keepdim=True).values
        return (scores - score_min) / (score_max - score_min).clamp_min(1e-6)
    raise ValueError(f"Unknown attention_score_norm: {norm_type}")

def _align_attention_scores(attention_scores, image_features, attn_weights):
    if attention_scores.shape[1] == image_features.shape[1]:
        return attention_scores
    if attention_scores.shape[1] + 1 == image_features.shape[1]:
        cls_score = attn_weights[:, :, 0, 0].sum(dim=1, keepdim=True)
        return torch.cat([cls_score, attention_scores], dim=1)
    raise ValueError(
        "Attention score length does not match image feature length: "
        f"{attention_scores.shape[1]} vs {image_features.shape[1]}"
    )

def _get_image_features_and_attention_scores(self, images):
    if not getattr(self, "use_attention_score", False):
        return self.model.get_vision_tower()(images), None

    vision_tower = self.model.get_vision_tower()
    with torch.no_grad():
        image_forward_outs = vision_tower.vision_tower(
            images.to(device=vision_tower.device, dtype=vision_tower.dtype),
            output_hidden_states=True,
            output_attentions=True,
        )
        image_features = vision_tower.feature_select(image_forward_outs).to(images.dtype)
        attention_layer = getattr(self, "attention_layer", -2)
        attn_weights = image_forward_outs.attentions[attention_layer]
        attention_scores = attn_weights[:, :, 0, 1:].sum(dim=1).to(image_features.dtype)
        attention_scores = _align_attention_scores(attention_scores, image_features, attn_weights)

    return image_features, attention_scores.detach()

def _combine_selector_and_attention_scores(self, logits, attention_scores):
    if attention_scores is None:
        return logits

    selector_scores = logits.squeeze(-1)
    norm_type = getattr(self, "attention_score_norm", "zscore")
    selector_scores = _normalize_token_scores(selector_scores, norm_type)
    attention_scores = _normalize_token_scores(attention_scores, norm_type)
    attention_lambda = getattr(self, "attention_lambda", 1.0)
    return (selector_scores + attention_lambda * attention_scores).unsqueeze(-1)

def encode_images(self, images):
    image_features, attention_scores = _get_image_features_and_attention_scores(self, images)
    # image_features = self.model.mm_projector(image_features)
    # print(">>>> We will sample tokens after projector. <<<<")
    logits = self.model.token_selector(image_features)
    logits = _combine_selector_and_attention_scores(self, logits, attention_scores)
    if self.training:
        if self.mode == 0:
            # print(">>>> We will sample tokens with gumbel-top-k. <<<<")
            mask, log_probs = gumbel_top_k(logits, self.k)
            row_idx = torch.arange(mask.size(0)).unsqueeze(1).repeat(1, self.k).to(image_features.device)
            col_idx = torch.stack([torch.where(mask[i])[0] for i in range(mask.size(0))]).to(image_features.device)
            image_features = image_features[row_idx, col_idx]
        elif self.mode == 1:
            print(">>>> We will sample tokens with Bernoulli. <<<<")
            assert logits.size(0) == 1, "Bernoulli sample is NOT avaliable when batch_size > 1."
            mask, log_probs = bernoulli_sample(logits, self.k)
            image_features = image_features[:, mask.squeeze().int(), :]
        elif self.mode == 2:
            print(">>>> We will sample tokens with torch.multinomial. <<<<")
            mask, log_probs = multinomial_sample(logits, self.k)
            row_idx = torch.arange(mask.size(0)).unsqueeze(1).repeat(1, self.k).to(image_features.device)
            col_idx = torch.stack([torch.where(mask[i])[0] for i in range(mask.size(0))]).to(image_features.device)
            image_features = image_features[row_idx, col_idx]
        elif self.mode == 3:
            # print(">>>> We will sample tokens with gumbel-top-k_strict. <<<<")
            mask, log_probs = gumbel_top_k_strict(logits, self.k)
            row_idx = torch.arange(mask.size(0)).unsqueeze(1).repeat(1, self.k).to(image_features.device)
            col_idx = torch.stack([torch.where(mask[i])[0] for i in range(mask.size(0))]).to(image_features.device)
            image_features = image_features[row_idx, col_idx]
        else:
            raise NotImplementedError(f"Mode:{self.mode} is not implemented. Please check your config.")
    else:
        _, topk_idx = logits.squeeze(-1).topk(self.k, dim=-1)
        mask = torch.zeros_like(logits.squeeze(-1))
        mask = mask.scatter(1, topk_idx, 1)
        row_idx = torch.arange(mask.size(0)).unsqueeze(1).repeat(1, self.k).to(image_features.device)
        col_idx = topk_idx.to(image_features.device)
        image_features = image_features[row_idx, col_idx]
        log_probs = None
    image_features = self.model.mm_projector(image_features)
    return image_features, mask, log_probs

def prepare_inputs_labels_for_multimodal(
    self, input_ids, position_ids, attention_mask, past_key_values, labels,
    images, image_sizes=None
):
    vision_tower = self.get_vision_tower()
    if vision_tower is None or images is None or input_ids.shape[1] == 1:
        ret = (input_ids, position_ids, attention_mask, past_key_values, None, labels)
        if self.training:
            ret += (None, None)
        return ret

    if type(images) is list or images.ndim == 5:
        if type(images) is list:
            images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
        concat_images = torch.cat([image for image in images], dim=0)
        image_features, mask, log_probs = self.encode_images(concat_images)
        split_sizes = [image.shape[0] for image in images]
        image_features = torch.split(image_features, split_sizes, dim=0)
        mm_patch_merge_type = getattr(self.config, 'mm_patch_merge_type', 'flat')
        image_aspect_ratio = getattr(self.config, 'image_aspect_ratio', 'square')
        if mm_patch_merge_type == 'flat':
            image_features = [x.flatten(0, 1) for x in image_features]
        elif mm_patch_merge_type.startswith('spatial'):
            new_image_features = []
            for image_idx, image_feature in enumerate(image_features):
                if image_feature.shape[0] > 1:
                    base_image_feature = image_feature[0]
                    image_feature = image_feature[1:]
                    height = width = self.get_vision_tower().num_patches_per_side
                    assert height * width == base_image_feature.shape[0]
                    if image_aspect_ratio == 'anyres':
                        num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, self.get_vision_tower().config.image_size)
                        image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                    else:
                        raise NotImplementedError
                    if 'unpad' in mm_patch_merge_type:
                        image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                        image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                        image_feature = unpad_image(image_feature, image_sizes[image_idx])
                        image_feature = torch.cat((
                            image_feature,
                            self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)
                        ), dim=-1)
                        image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                    else:
                        image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                        image_feature = image_feature.flatten(0, 3)
                    image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                else:
                    image_feature = image_feature[0]
                    if 'unpad' in mm_patch_merge_type:
                        image_feature = torch.cat((
                            image_feature,
                            self.model.image_newline[None].to(image_feature.device)
                        ), dim=0)
                new_image_features.append(image_feature)
            image_features = new_image_features
        else:
            raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
    else:
        image_features, mask, log_probs = self.encode_images(images)

    # TODO: image start / end is not implemented here to support pretraining.
    if getattr(self.config, 'tune_mm_mlp_adapter', False) and getattr(self.config, 'mm_use_im_start_end', False):
        raise NotImplementedError

    # Let's just add dummy tensors if they do not exist,
    # it is a headache to deal with None all the time.
    # But it is not ideal, and if you have a better idea,
    # please open an issue / submit a PR, thanks.
    _labels = labels
    _position_ids = position_ids
    _attention_mask = attention_mask
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        attention_mask = attention_mask.bool()
    if position_ids is None:
        position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
    if labels is None:
        labels = torch.full_like(input_ids, IGNORE_INDEX)

    # remove the padding using attention_mask -- FIXME
    _input_ids = input_ids
    input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
    labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

    new_input_embeds = []
    new_labels = []
    cur_image_idx = 0
    for batch_idx, cur_input_ids in enumerate(input_ids):
        num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
        if num_images == 0:
            cur_image_features = image_features[cur_image_idx]
            cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
            cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
            new_input_embeds.append(cur_input_embeds)
            new_labels.append(labels[batch_idx])
            cur_image_idx += 1
            continue

        image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
        cur_input_ids_noim = []
        cur_labels = labels[batch_idx]
        cur_labels_noim = []
        for i in range(len(image_token_indices) - 1):
            cur_input_ids_noim.append(cur_input_ids[image_token_indices[i]+1:image_token_indices[i+1]])
            cur_labels_noim.append(cur_labels[image_token_indices[i]+1:image_token_indices[i+1]])
        split_sizes = [x.shape[0] for x in cur_labels_noim]
        cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
        cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
        cur_new_input_embeds = []
        cur_new_labels = []

        for i in range(num_images + 1):
            cur_new_input_embeds.append(cur_input_embeds_no_im[i])
            cur_new_labels.append(cur_labels_noim[i])
            if i < num_images:
                cur_image_features = image_features[cur_image_idx]
                cur_image_idx += 1
                cur_new_input_embeds.append(cur_image_features)
                cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

        cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

        cur_new_input_embeds = torch.cat(cur_new_input_embeds)
        cur_new_labels = torch.cat(cur_new_labels)

        new_input_embeds.append(cur_new_input_embeds)
        new_labels.append(cur_new_labels)

    # Truncate sequences to max length as image embeddings can make the sequence longer
    tokenizer_model_max_length = getattr(self.config, 'tokenizer_model_max_length', None)
    if tokenizer_model_max_length is not None:
        new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
        new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

    # Combine them
    max_len = max(x.shape[0] for x in new_input_embeds)
    batch_size = len(new_input_embeds)

    new_input_embeds_padded = []
    new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
    attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
    position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

    for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
        cur_len = cur_new_embed.shape[0]
        if getattr(self.config, 'tokenizer_padding_side', 'right') == "left":
            new_input_embeds_padded.append(torch.cat((
                torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                cur_new_embed
            ), dim=0))
            if cur_len > 0:
                new_labels_padded[i, -cur_len:] = cur_new_labels
                attention_mask[i, -cur_len:] = True
                position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
        else:
            new_input_embeds_padded.append(torch.cat((
                cur_new_embed,
                torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)
            ), dim=0))
            if cur_len > 0:
                new_labels_padded[i, :cur_len] = cur_new_labels
                attention_mask[i, :cur_len] = True
                position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

    new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

    if _labels is None:
        new_labels = None
    else:
        new_labels = new_labels_padded

    if _attention_mask is None:
        attention_mask = None
    else:
        attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

    if _position_ids is None:
        position_ids = None

    ret = (None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels)
    if self.training:
        ret += (mask, log_probs)
    return ret
