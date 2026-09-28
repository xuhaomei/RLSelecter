from llava.train.llava_trainer import LLaVATrainer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.trainer import Trainer
from transformers.modeling_utils import unwrap_model
import torch
import os
from torch.nn import CrossEntropyLoss

def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                print(name, 'no ignore status')
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True, name=k).cpu() for k, v in to_return.items()}
    return to_return

class QwenTokenSelectorTrainer(Trainer):
    import torch
from transformers.trainer import unwrap_model


class QwenTokenSelectorTrainer(Trainer):

    def _zero_loss(self, model):
        """
        Return a differentiable zero loss, so Trainer.backward() will not crash
        when the batch has no image/video and therefore no selector log_probs.
        """
        for p in model.parameters():
            if p.requires_grad:
                return p.sum() * 0.0

        device = next(model.parameters()).device
        return torch.zeros((), device=device, requires_grad=True)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        reward_list = []
        log_probs_list = []
        outputs_for_return = None

        raw_model = unwrap_model(model)

        sample_num = getattr(self.args, "sample_num", 1)
        alpha = getattr(self.args, "alpha_pg_loss", 1.0)

        for _ in range(sample_num):
            outputs_tuple = model(**inputs)

            # Your forward returns: output, my_loss, log_probs
            output = outputs_tuple[0]
            my_loss = outputs_tuple[1]
            log_probs = outputs_tuple[2]

            outputs_for_return = output

            if log_probs is None:
                loss = self._zero_loss(model)
                return (loss, outputs_for_return) if return_outputs else loss

            # CE loss is only used as reward. Do not backprop through CE.
            reward = -my_loss.detach()

            reward_list.append(reward)
            log_probs_list.append(log_probs)

        reward_list = torch.stack(reward_list, dim=0)          # [S, B]
        log_probs_list = torch.stack(log_probs_list, dim=0)    # [S, B] or [S, B, K]

        self.log({"reward": reward_list.mean().item()})

        # Baseline across stochastic samples for each training example.
        # This is the same idea as your LLaVA implementation.
        reward_list = reward_list - reward_list.mean(dim=0, keepdim=True)

        # If log_probs contains token-level/action-level log probabilities,
        # sum them to get one log probability per sampled action.
        while log_probs_list.dim() > reward_list.dim():
            log_probs_list = log_probs_list.sum(dim=-1)

        if log_probs_list.shape != reward_list.shape:
            raise ValueError(
                f"log_probs and reward shape mismatch: "
                f"log_probs={tuple(log_probs_list.shape)}, "
                f"reward={tuple(reward_list.shape)}. "
                f"Please check whether selector log_probs are reduced per sample."
            )

        loss = -(log_probs_list * reward_list).mean() * alpha

        return (loss, outputs_for_return) if return_outputs else loss

    # def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
    #     reward_list = []
    #     log_probs_list = []
    #     has_no_image = False
    #     model = unwrap_model(model)
    #     for _ in range(self.args.sample_num):
    #         outputs_tuple = model(**inputs)
    #         outputs = outputs_tuple[0]  # Get the main output
    #         ce_loss = outputs_tuple[1]
    #         # Save past state if it exists
    #         # TODO: this needs to be fixed and made cleaner later.
    #         if self.args.past_index >= 0:
    #             self._past = outputs[self.args.past_index]

    #         # Bernoulli sample
    #         if model.mode == 1:
    #             lambda_r = self.args.lambda_r
    #             mask = outputs_tuple[3]
    #             keep_ratio = mask.sum() / 576
    #             r_target = model.k / 576
    #             reward = - ce_loss.detach() - lambda_r * (keep_ratio - r_target)**2   # Detach to avoid backprop through reward
    #         else:
    #             reward = - ce_loss.detach()
    #         log_probs = outputs_tuple[2] 
    #         if log_probs is None:
    #             has_no_image = True
    #             break
    #         reward_list.append(reward)
    #         log_probs_list.append(log_probs.squeeze()) # (B,)

    #     if has_no_image:
    #         loss = torch.tensor(0.0, device=model.device, requires_grad=False)
    #         return (loss, outputs) if return_outputs else loss
    #     alpha = self.args.alpha_pg_loss
    #     reward_list = torch.stack(reward_list) # (Sample_num,B)
    #     self.log({'reward': reward_list.mean().item()})

    #     reward_list = reward_list - reward_list.mean(dim=0)
    #     log_probs_list = torch.stack(log_probs_list) #(Sample_num,B)
    #     loss = - (log_probs_list * reward_list).mean() * alpha

    #     return (loss, outputs) if return_outputs else loss
    
    def _save_checkpoint(self, model, trial, metrics=None):
        from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)

        # Only save Selector
        keys_to_match = ['token_selector']
        model = unwrap_model(model)

        weight_to_save = get_mm_adapter_state_maybe_zero_3(model.named_parameters(), keys_to_match)

        if self.args.local_rank == 0 or self.args.local_rank == -1:
            model.config.save_pretrained(output_dir)
            torch.save(weight_to_save, os.path.join(output_dir, "token_selector.bin"))

    def _save(self, output_dir=None, state_dict=None):
        pass
