# bidirectional_qwen3_token_classification.py
import torch
import torch.nn as nn
from typing import Optional, Union, Tuple, List

from transformers.modeling_outputs import TokenClassifierOutput
from transformers.utils import add_start_docstrings, add_start_docstrings_to_model_forward

from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Model,
    Qwen3PreTrainedModel,
)

QWEN3_START_DOCSTRING = r"""
Qwen3 bidirectional token classification head.
Run the base model twice (forward & reversed), flip back the reversed
sequence’s hidden states, then fuse (here: sum) and classify per token.
"""

QWEN3_INPUTS_DOCSTRING = r"""
Args:
    input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
        The input token ids.
    attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
        1 for tokens that are **not masked**, 0 for masked tokens.
    input_ids_reversed (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
        Reversed token ids for the same sentence.
    attention_mask_reversed (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
        Attention mask for the reversed sequence.
    position_ids, past_key_values, inputs_embeds, labels, use_cache, output_attentions,
    output_hidden_states, return_dict: same semantics as HF token classification models.
"""

@add_start_docstrings(
    """
The Qwen3 transformer with a bidirectional token classification head on top (linear layer).
This mirrors your Llama-based implementation, but uses Qwen3 as the backbone.  # fcl_mine_version
    """,
    QWEN3_START_DOCSTRING,
)
class Qwen3ForSequencialTokenClassification(Qwen3PreTrainedModel):
    config_class = Qwen3Config

    def __init__(self, config: Qwen3Config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = Qwen3Model(config)

        if getattr(config, "classifier_dropout", None) is not None:
            classifier_dropout = config.classifier_dropout
        elif getattr(config, "hidden_dropout", None) is not None:
            classifier_dropout = config.hidden_dropout
        else:
            classifier_dropout = 0.1

        self.dropout = nn.Dropout(classifier_dropout)
        self.score = nn.Linear(config.hidden_size, config.num_labels)

        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    @add_start_docstrings_to_model_forward(QWEN3_INPUTS_DOCSTRING)
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        # input_ids_reversed: Optional[torch.LongTensor] = None,
        # attention_mask_reversed: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, TokenClassifierOutput]:

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # forward (normal order)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)

        # # forward (reversed order)
        # if input_ids_reversed is None:
        #     raise ValueError("`input_ids_reversed` must be provided for bidirectional training.")
        # outputs_reversed = self.model(
        #     input_ids=input_ids_reversed,
        #     attention_mask=attention_mask_reversed,
        #     position_ids=position_ids,
        #     past_key_values=past_key_values,
        #     inputs_embeds=None,  # use ids; do not mix with forward embeds
        #     use_cache=use_cache,
        #     output_attentions=output_attentions,
        #     output_hidden_states=output_hidden_states,
        #     return_dict=return_dict,
        # )
        # sequence_output_reversed = outputs_reversed[0]
        # sequence_output_reversed = self.dropout(sequence_output_reversed)

        # flip time dimension back
        # sequence_output_reversed_reversed = torch.flip(sequence_output_reversed, dims=[1])

        # fuse two directions (sum; you can change to concat+linear if desired)
        # sequence_output_combine = sequence_output + sequence_output_reversed_reversed

        logits = self.score(sequence_output)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
