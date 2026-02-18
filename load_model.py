import torch
import numpy as np
import sys
sys.path.append('.')

from slr_network_multi import SLRModel
from torchinfo import summary
from collections import OrderedDict

gloss_dict = np.load('./preprocess/phoenix2014/gloss_dict.npy', allow_pickle=True).item()
num_classes = len(gloss_dict) + 1

ckpt = torch.load('../weights/phoenix2014_dev_18.01_test_18.28.pt', map_location='cpu')
state_dict = OrderedDict([(k.replace('.module', ''), v) for k, v in ckpt['model_state_dict'].items()])

model = SLRModel(
    num_classes=num_classes,
    c2d_type='slowfast101',
    conv_type=2,
    use_bn=1,
    share_classifier=1,
    weight_norm=True,
    gloss_dict=gloss_dict,
    loss_weights={'SeqCTC': 1.0, 'ConvCTC': 1.0, 'Dist': 25.0, 'Slow': 0.25, 'Fast': 0.25},
    load_pkl=False,
    slowfast_config='SLOWFAST_64x2_R101_50_50.yaml',
    slowfast_args=[]
)
model.load_state_dict(state_dict, strict=True)
model.eval()
print("Model loaded successfully!\n")

# 1. torchinfo on just the visual backbone (avoids decoder issues)
print("=== SlowFast Backbone Summary ===")
summary(model.conv2d,
        col_names=["input_size", "output_size", "num_params"], 
        input_size=(1, 3, 64, 224, 224), 
        device='cpu')

# 2. Full forward pass
print("\n=== Full Forward Pass ===")
dummy_input = torch.randn(1, 64, 3, 224, 224)
vid_len = torch.LongTensor([64])
label = torch.LongTensor([1, 2, 3])
label_len = torch.LongTensor([3])

with torch.no_grad():
    output = model(dummy_input, vid_len, label, label_len)
    print("Output type:", type(output))
    if isinstance(output, dict):
        for k, v in output.items():
            if hasattr(v, 'shape'):
                print(f"  {k}: {v.shape}")
            else:
                print(f"  {k}: {v}")


