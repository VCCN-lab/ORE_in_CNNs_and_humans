
import sys
def set_path():
    paths = [
            '/data/elaheh_akbari/ORE/',
            '/data/elaheh_akbari/ORE/sdnn-otherrace',
            '/data/elaheh_akbari/ORE/sdnn-otherrace/models',
            '/data/elaheh_akbari/ORE/sdnn-otherrace/training',
            '/data/elaheh_akbari/ORE/sdnn-otherrace/training/utils',
            '/data/elaheh_akbari/ORE/sdnn_otherrace/lesioning',
            '/data/elaheh_akbari/ORE/sdnn_otherrace/lesioning/lesions'
            '/data/elaheh_akbari/ORE/sdnn-otherrace/lesioning/visualizations'
        ]
    sys.path.extend(paths)
set_path()
from toolsElah import get_models
from utils import helper
import numpy as np





def get_act(directory, model, max_samples, selected_layers):
    validator = helper.Validator(name='ore_validator', 
                                model=model, 
                                batch_size=5, 
                                data_dir=directory, 
                                ngpus=1, 
                                workers=4, 
                                task=None, 
                                max_samples=max_samples, 
                                maxout=True, 
                                read_seed=0, 
                                shuffle=False, 
                                data_subdir='test', 
                                includePaths=False)

    num_imgs = len(validator.dataset)
    print(f"Number of images are {num_imgs}")
    activations, _  = helper.gradients_and_activations(trainer=None,
                                                            validator=validator,
                                                            activations=True,
                                                            gradients=False,
                                                            max_batches=100, 
                                                            notebook=True)
    

    layer_activations= {}

    for layer in selected_layers:
        layer_activations_for_layer = []
        if layer < 30:
            for batch in range(len(activations)):
                x = np.asarray(activations[batch][layer])
                A = x
                A = np.reshape(A, (A.shape[0], A.shape[1], np.prod(A.shape[2:])))
    #             A = np.mean(A ,axis=2)
                layer_activations_for_layer.append(A)
        elif layer > 30:
            for batch in range(len(activations)):
                x = np.asarray(activations[batch][layer])
                A = x
    #             A = np.reshape(A, (A.shape[0], A.shape[1], np.prod(A.shape[2:])))
    #             A = np.mean(A ,axis=2)
                layer_activations_for_layer.append(A)
        
        layer_activations_for_layer = np.array(layer_activations_for_layer)  # Convert to numpy array
        layer_activations[layer] = layer_activations_for_layer
    
    
    return layer_activations