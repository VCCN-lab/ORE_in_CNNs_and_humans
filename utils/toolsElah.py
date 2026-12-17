import torch.nn as nn
from torch.utils.data import Dataset
from torchvision.datasets.folder import pil_loader
import torch
from PIL import Image
import numpy as np
import cv2
from skimage.metrics import structural_similarity as ssim
from utils import helper
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ngpus = 1 

def get_models(configfile):
    config = helper.Config(config_file=configfile)
    model, _ = config.get_model(pretrained=True, ngpus=ngpus, dataParallel=True, epoch=-1)
    return model
    
 
 

   
def get_models_epochs(configfile,epoch_ind):
    config = helper.Config(config_file=configfile)
    model, _ = config.get_model(pretrained=True, ngpus=ngpus, dataParallel=True, epoch=epoch_ind)
    return model  
    


class FeatureExtractorVGG(nn.Module):
    def __init__(self, original_vgg):
        super(FeatureExtractorVGG, self).__init__()
        
        # Feature extractor (keep only the 'features' part)
        self.features = original_vgg.module.features  # If using DataParallel
        
    def forward(self, x):
        x = self.features(x)
        return x

class FeatureClassifierVGG(nn.Module):
    def __init__(self, feature_extractor_model, num_classes):
        super(FeatureClassifierVGG, self).__init__()
        
        # Use the provided feature extractor model
        self.feature_extractor = feature_extractor_model
        
        # Add a new classifier layer
        self.classifier = nn.Sequential(
            nn.Linear(25088, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)  # Number of output classes
        )
        
    def forward(self, x):
        # Extract features using the feature extractor
        features = self.feature_extractor(x)
        
        # Flatten the features
        features = features.view(features.size(0), -1)
        
        # Pass the flattened features through the classifier
        output = self.classifier(features)
        return output


class CustomImageDataset(Dataset):
    def __init__(self, samples, transform=None, train=True):
        self.samples = samples
        self.transform = transform
        self.train = train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        image = pil_loader(image_path)
        image = self.transform(image)
        return image, label



def compute_image_similarity(image, path_ave_image):
    ''' Gets image as img = visualizer.create_unit_visualization and the path to the average image and compares
    the correlation between the two- used for unit visualization
    '''
    template = Image.open(path_ave_image)
    image_np = np.array(image)
    template_np = np.array(template)
    if len(image_np.shape) == 3:
        image_gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    else:
        image_gray = image_np

    if len(template_np.shape) == 3:
        template_gray = cv2.cvtColor(template_np, cv2.COLOR_BGR2GRAY)
    else:
        template_gray = template_np

    correlation_map = cv2.matchTemplate(image_gray, template_gray, cv2.TM_CCORR_NORMED)
    average_similarity = np.mean(correlation_map)

    return  average_similarity 


def compute_image_similarity_ssim(image, path_ave_image):
    ''' Gets image as img = visualizer.create_unit_visualization which is a PIL image
    and the path to the average image and compares
    the SSIM between the two- used for unit visualization
    '''
    template = cv2.imread(path_ave_image)

    # Convert PIL images to NumPy arrays
    image_np = np.array(image)
    template_np = np.array(template)


    if len(image_np.shape) == 3:
        image_gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    else:
        image_gray = image_np

    if len(template_np.shape) == 3:
        template_gray = cv2.cvtColor(template_np, cv2.COLOR_BGR2GRAY)
    else:
        template_gray = template_np

    
    template_resized = cv2.resize(template_gray, (image_gray.shape[1], image_gray.shape[0]))

    ssim_score, _ = ssim(image_gray, template_resized, full=True)

    return ssim_score




def compute_image_similarity_mse(image, path_ave_image):
    ''' Gets image as img = visualizer.create_unit_visualization and the path to the average image and compares
    the MSE between the two- used for unit visualization
    '''
    template = Image.open(path_ave_image)
    template = template.resize(image.size, Image.ANTIALIAS)
    image_np = np.array(image)
    template_np = np.array(template)
    if len(image_np.shape) == 3:
        image_gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    else:
        image_gray = image_np

    if len(template_np.shape) == 3:
        template_gray = cv2.cvtColor(template_np, cv2.COLOR_BGR2GRAY)
    else:
        template_gray = template_np

    mse = np.mean((image_gray - template_gray) ** 2)
    
    return mse






def barplot_annotate_brackets(num1, num2, data, center, height, yerr=None, dh=.05, barh=.05, fs=None, maxasterix=None):
    """ 
    Annotate barplot with p-values.

    :param num1: number of left bar to put bracket over
    :param num2: number of right bar to put bracket over
    :param data: string to write or number for generating asterixes
    :param center: centers of all bars (like plt.bar() input)
    :param height: heights of all bars (like plt.bar() input)
    :param yerr: yerrs of all bars (like plt.bar() input)
    :param dh: height offset over bar / bar + yerr in axes coordinates (0 to 1)
    :param barh: bar height in axes coordinates (0 to 1)
    :param fs: font size
    :param maxasterix: maximum number of asterixes to write (for very small p-values)
    """

    if type(data) is str:
        text = data
    else:
        # * is p < 0.05
        # ** is p < 0.005
        # *** is p < 0.0005
        # etc.
        text = ''
        p = .05

        while data < p:
            text += '*'
            p /= 10.

            if maxasterix and len(text) == maxasterix:
                break

        if len(text) == 0:
            text = 'n. s.'

    lx, ly = center[num1], height[num1]
    rx, ry = center[num2], height[num2]

    if yerr:
        ly += yerr[num1]
        ry += yerr[num2]

    ax_y0, ax_y1 = plt.gca().get_ylim()
    dh *= (ax_y1 - ax_y0)
    barh *= (ax_y1 - ax_y0)

    y = max(ly, ry) + dh

    barx = [lx, lx, rx, rx]
    bary = [y, y+barh, y+barh, y]
    mid = ((lx+rx)/2, y+barh)

    plt.plot(barx, bary, c='black')

    kwargs = dict(ha='center', va='bottom')
    if fs is not None:
        kwargs['fontsize'] = fs

    plt.text(*mid, text, **kwargs)
    
    
    