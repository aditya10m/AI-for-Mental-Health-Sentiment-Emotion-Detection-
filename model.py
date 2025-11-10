import torch
import torch.nn as nn
from transformers import AutoModel

class SentimentEmotionModel(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        self.lstm = nn.LSTM(self.transformer.config.hidden_size, 256, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(256*2, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        lstm_out, _ = self.lstm(hidden_states)
        pooled = lstm_out[:, -1, :]
        return self.fc(pooled)