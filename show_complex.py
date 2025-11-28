from torchscan import summary
from ptflops import get_model_complexity_info
import models
from config import parse_args
args = parse_args()
#net = models.MyLadderNet(inplanes=args.in_channels,num_classes=args.classes,layers=3,filters=16)
net = models.UNetFamily.U_Net(1,2)
#net = models.build_resunetplusplus(2)
#net = models.AttU_Net(img_ch=1,output_ch=2)
# net = models.TransUNet(img_dim=48,
#                           in_channels=1,
#                           out_channels=128,
#                           head_num=4,
#                           mlp_dim=512,
#                           block_num=8,
#                           path_dim=16,
#                           class_num=2)
input_res = (1, 48, 48)
macs, params = get_model_complexity_info(net, input_res, as_strings=True, print_per_layer_stat=True)
print(f"模型 FLOPs: {macs}")
print(f"模型参数量: {params}")