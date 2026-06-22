import requests
from PIL import Image

import torch
from prolip.model import ProLIPHF
from transformers import CLIPProcessor
from prolip.tokenizer import HFTokenizer
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# ClipProcessor : preprocessing of images and text:
# Image preprocessing: Resize: Clip expects images to be 224x224, Center crop: Clip expects images to be center cropped,
#Normalize: Clip expects images to be normalized with mean and std, Conversion to tensors: Images converted from matrix to tensors
# Text preprocessing: texts are tokenized and padded
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
# ProLIPHF: ProLIP model for HuggingFace, used for probbilistic image-text retrieval
model = ProLIPHF.from_pretrained("SanghyukChun/ProLIP-ViT-B-16-DC-1B-12_8B")
# HFTokenizer: Tokenizer is used to tokenize the text and convert it to ids
tokenizer = HFTokenizer("timm/ViT-B-16-SigLIP", context_length=64, clean="canonicalize")

# Each embedding is represented as a Gaussian distribution with mean and std, instead of a single vector 
# The mean is the center of the Gaussian distribution(= the embedding) and the std is the spread of the distribution(= the uncertainty)
# Calculate a measure of how well one probabilistic distribution is contained or included within another dist
# Output: Scalar value, The larger the value, the more likely the first distribution is contained within the second distribution
# The smaller the value, the less likely the first distribution is contained within the second distribution
# Qantify ho well the image dist is captured by the text dist
def inclusion_test(mu1, logsigma_sq1, mu2, logsigma_sq2):
    """ Test if mu1, logsigma_sq1 is included in mu2, logsigma_sq2
    The test returns a large value if 1 is included in 2, otherwise returns a small value
    """
    inv_sigma_sq1 = torch.exp(-logsigma_sq1)
    inv_sigma_sq2 = torch.exp(-logsigma_sq2)

    # The inclusion test is based on the following equation:
    # a value : precision of the two distributions
    # higher precision (lower variance), more concentrated around their means, likely to be included in each other
    # The 1st dist has lower precision than the 2nd dist -> 1st more likely to be included in the 2nd dist
    a = inv_sigma_sq1 + 0.5 * inv_sigma_sq2

    # b value : difference in mean of the two distributions. The closer the means are, the larger the value, the more likely the first distribution is included in the second distribution
    b = 2 * mu1 * inv_sigma_sq1 + mu2 * inv_sigma_sq2
    # c value : the difference in variance of the two distributions. The smaller the variance, the larger the value, the more likely the first distribution is included in the second distribution
    c = mu1 ** 2 * inv_sigma_sq1 + 0.5 * mu2 ** 2 * inv_sigma_sq2

    return -2 * logsigma_sq1 - logsigma_sq2 - 0.5 * torch.log(a) + b ** 2 / 4 / a - c

# Load an image from the internet and preprocess it: image is a cat on a pink blanket 
url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

# The processor is used to preprocess the image and convert it to tensors: take the image, resize it to 224x224, center crop it, normalize it with mean and std, convert it to tensors
inputs = processor(images=image, return_tensors="pt", padding=True)

texts = ["A couple of cats laying on top of a pink blanket.", "A man walks through a flooded road during a rainstorm", "photo"]
# tokenizer used to tokenize the text and convert it to ids: take the text, tokenize it, pad it, convert it to ids
texts = tokenizer(texts) 

import matplotlib.pyplot as plt
plt.figure()
# Display the image
plt.imshow(image)
plt.show()
plt.close()

# model used to get the image and text features: take the image and texts, pass it through the model, get the image and texts features
outputs = model(image=inputs["pixel_values"], text=texts)


# image_features and text_features are represented as a Gaussian distribution with mean and std, instead of a single vector
# l2_logit = L2 distance = dot product of the image and text features
l2_logit = outputs["image_features"]["mean"] @ outputs["text_features"]["mean"].T
i_unc = torch.exp(outputs["image_features"]["std"]).sum(dim=-1)
t_unc = torch.exp(outputs["text_features"]["std"]).sum(dim=-1)

# csd method calculates uncertainty-aware logits: subtracting the uncertainty of the image and text features from the mean-only logits
# 
csd_logit = l2_logit - 0.5 * t_unc
csd_logit2 = l2_logit.T - 0.5 * i_unc

# mean-only logits: the dot product of the image and text features.
# L2 distances: to mesure similarity btw image and text feature vectors
# The larger the value, the more similar the two vectors are here :
# Output= [ 0.2314, -0.2199,  0.1002] --> first text match better the image
print("Mean-only image-to-text logits (by L2 distance):", l2_logit)

# Outputs the similarity btw the image and text feature vetcors, but now adusted for the uncertainty 
print("Uncertainty-aware image-to-text logits (by CSD):", csd_logit)

# Values mesure how well the text description aign with the image 
print("Uncertainty-aware text-to-image logits (by CSD):", csd_logit2.T)

# Image uncertainty : tensor[0.0145] low value -> model is confident about the image features 
print("Image uncertainty: ", i_unc)

# Text uncertainty : tensor[0.0419,0.0398,0.0599] higher values -> model is less confident about the text embeddings 
print("Text uncertainty: ", t_unc)

# Inclusion test: The larger the value, the more likely the first distribution is contained within the second distribution
# Higher value -> image and text are significantly aligned
print("Test 1.")
print(inclusion_test(
    outputs["image_features"]["mean"][0], outputs["image_features"]["std"][0],
    outputs["text_features"]["mean"][0], outputs["text_features"]["std"][0]
).mean())

print()
print("Test 2.")
print(inclusion_test(
    outputs["image_features"]["mean"][0], outputs["image_features"]["std"][0],
    outputs["text_features"]["mean"][1], outputs["text_features"]["std"][1]
).mean())

print()
print("Test 3.")
print(inclusion_test(
    outputs["image_features"]["mean"][0], outputs["image_features"]["std"][0],
    outputs["text_features"]["mean"][2], outputs["text_features"]["std"][2]
).mean())
