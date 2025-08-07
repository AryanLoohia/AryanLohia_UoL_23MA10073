# import torch

# model = torch.load("D:/Yelp_v1.pt", map_location="cpu")
# print(type(model))

import torch

state_dict = torch.load("D:/Yelp_v1.pt", map_location="cpu")
for key in list(state_dict.keys())[:20]:
    print(key)
