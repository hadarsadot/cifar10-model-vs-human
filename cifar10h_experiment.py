import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
import time
import copy

# =============================================================================
# Global Reproducibility Configuration
# =============================================================================
def set_seed(seed=42):
    """Sets seeds for reproducibility across all libraries."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# =============================================================================
# Part 1: Exploratory Data Analysis (EDA)
# =============================================================================

def perform_exploration(full_dataset):
    """
    Performs 3 analytical procedures:
    1. Intensity Deviation: Finds photometric biases per class.
    2. Spatial Variance Heatmap: Identifies pixel-wise instability.
    3. Similarity Matrix: Measures Euclidean distance (L2) between class centroids.
    """
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    labels = np.array(full_dataset.targets)
    
    # Representative sample of 5,000 images for statistical stability
    sample_indices = np.random.choice(len(full_dataset), 5000, replace=False)
    all_sample_imgs = torch.stack([full_dataset[i][0] for i in sample_indices])

    # --- Analysis 1: Pixel Intensity Deviation ---
    global_hist, bin_edges = np.histogram(all_sample_imgs.numpy().flatten(), bins=50, range=(0,1), density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    plt.figure(figsize=(12, 6))
    for i in range(10):
        class_indices = [idx for idx in sample_indices if labels[idx] == i][:200]
        if not class_indices: continue
        class_imgs = torch.stack([full_dataset[idx][0] for idx in class_indices])
        class_hist, _ = np.histogram(class_imgs.numpy().flatten(), bins=50, range=(0,1), density=True)
        plt.plot(bin_centers, class_hist - global_hist, label=classes[i], linewidth=1.5)

    plt.axhline(0, color='black', linestyle='--', alpha=0.5)
    plt.title("Insight 1: Intensity Deviation (Class vs Global Mean)")
    plt.xlabel("Intensity Value")
    plt.ylabel("Deviation Intensity")
    plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    plt.savefig('pixel_deviation.png', bbox_inches='tight')
    plt.close()

    # --- Analysis 2: Spatial Variance Heatmap ---
    pixel_variance = torch.var(all_sample_imgs, dim=0).mean(dim=0).numpy()
    plt.figure(figsize=(8, 6))
    plt.imshow(pixel_variance, cmap='hot')
    plt.colorbar(label='Variance Intensity')
    plt.title("Insight 2: Spatial Variance Heatmap")
    plt.savefig('pixel_variance_heatmap.png')
    plt.close()

    # --- Analysis 3: Inter-class Similarity Matrix ---
    avg_images = []
    for i in range(10):
        c_idx = np.where(labels == i)[0][:1000]
        c_imgs = torch.stack([full_dataset[idx][0] for idx in c_idx])
        avg_images.append(torch.mean(c_imgs, dim=0).flatten())

    dist_matrix = np.zeros((10, 10))
    for i in range(10):
        for j in range(10):
            dist_matrix[i, j] = torch.dist(avg_images[i], avg_images[j]).item()

    plt.figure(figsize=(10, 8))
    plt.imshow(dist_matrix, cmap='viridis_r') 
    plt.colorbar(label='Euclidean Distance (L2)')
    plt.xticks(range(10), classes, rotation=45)
    plt.yticks(range(10), classes)
    plt.title("Insight 3: Inter-class Similarity Matrix (L2 Distance)")
    plt.savefig('class_similarity_matrix.png', bbox_inches='tight')
    plt.close()

def run_eda_pipeline():
    """Loads raw unnormalized data purely for statistical exploration."""
    print("\n--- Running Exploratory Data Analysis (EDA) ---")
    transform = transforms.ToTensor()
    full_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    perform_exploration(full_dataset)
    print("Files generated: pixel_deviation.png, pixel_variance_heatmap.png, class_similarity_matrix.png")

# =============================================================================
# Part 1.5: Data Preparation for Machine Learning (Normalization)
# =============================================================================

_DATASET_STATS_CACHE = None  # Module-level cache to avoid recomputing on every get_dataloaders call

def calculate_dataset_stats():
    """Calculates the exact Mean and Std of the CIFAR-10 training set for ML normalization.
    Results are cached after the first call so that repeated calls within the same run
    (e.g., once per hyperparameter configuration) do not re-scan the entire dataset.
    NOTE: The split uses the same deterministic convention as get_dataloaders – the first
    5,000 indices (after a seed-42 shuffle) are reserved for validation, so stats are
    computed strictly on the 45,000 training examples.
    """
    global _DATASET_STATS_CACHE
    if _DATASET_STATS_CACHE is not None:
        return _DATASET_STATS_CACHE

    # Reproduce the exact same shuffle used in get_dataloaders so that the
    # validation indices are excluded from statistics computation.
    full_train_ds = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms.ToTensor())
    indices = np.arange(50000)
    rng = np.random.RandomState(42)
    rng.shuffle(indices)
    train_indices = indices[5000:]  # first 5000 (after shuffle) reserved for validation

    train_subset = Subset(full_train_ds, train_indices)
    loader = DataLoader(train_subset, batch_size=1024, shuffle=False)

    cnt = 0
    fst_moment = torch.zeros(3)
    snd_moment = torch.zeros(3)

    for images, _ in loader:
        b, c, h, w = images.shape
        nb_pixels = b * h * w
        sum_ = torch.sum(images, dim=[0, 2, 3])
        sum_of_square = torch.sum(images ** 2, dim=[0, 2, 3])
        fst_moment = (fst_moment * cnt + sum_) / (cnt + nb_pixels)
        snd_moment = (snd_moment * cnt + sum_of_square) / (cnt + nb_pixels)
        cnt += nb_pixels

    mean = fst_moment
    std = torch.sqrt(snd_moment - mean ** 2)
    _DATASET_STATS_CACHE = (mean, std)
    return mean, std

def get_transform(mean, std, aug_level=0):
    # Standard mandatory operations: Convert to tensor and apply normalization
    base_transforms = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    
    if aug_level == 0:
        # Level 0: No augmentation, strictly baseline preprocessing
        return transforms.Compose(base_transforms)
        
    elif aug_level == 1:
        # Level 1: Basic geometric spatial invariance
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5), # Standard flip for CIFAR-10
            transforms.RandomCrop(32, padding=4)    # Shift with zero-padding
        ] + base_transforms)
        
    elif aug_level == 2:
        # Level 2: Combined geometric and photometric random transformations
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(32, padding=4),
            # Randomly change brightness, contrast, and saturation by up to 20%
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
        ] + base_transforms)


def get_dataloaders(validation_size=5000, batch_size=128, aug_level=0):
    """Unified function for Train, Val, and Test loaders with optional augmentation."""
    mean, std = calculate_dataset_stats()
    
    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    train_transform = get_transform(mean, std, aug_level=aug_level)   
    full_train = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    val_ds = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=base_transform)
    test_ds = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=base_transform)
    
    # Use a local RandomState so this shuffle is always identical to the one in
    # calculate_dataset_stats (seed=42) and does not disturb the global numpy RNG.
    indices = np.arange(len(full_train))
    rng = np.random.RandomState(42)
    rng.shuffle(indices)
    
    train_subset = Subset(full_train, indices[validation_size:])
    val_subset = Subset(val_ds, indices[:validation_size]) 
    
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

# =============================================================================
# Part 2.1: Vanilla MLP Architecture & Training Engine
# =============================================================================

class VanillaMLP(nn.Module):
    def __init__(self, input_dim=3072, hidden_layers=[512, 256], num_classes=10):
        super(VanillaMLP, self).__init__()
        layers = []
        last_dim = input_dim
        for h_dim in hidden_layers:
            linear = nn.Linear(last_dim, h_dim)
            layers.append(linear)
            layers.append(nn.ReLU())
            last_dim = h_dim
            
        out_layer = nn.Linear(last_dim, num_classes)
        layers.append(out_layer)
        self.network = nn.Sequential(*layers)

        # Apply Kaiming Normal (He) initialization to all linear layers, consistent
        # with ImprovedMLP.  Hidden layers use ReLU so fan_out + nonlinearity='relu'
        # is correct; the output layer uses the same scheme for uniformity.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.network(x.view(x.size(0), -1))

def train_with_early_stopping(model, train_loader, val_loader, criterion, optimizer, num_epochs=30, patience=5, device='cpu'):
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    no_improve = 0
    
    for epoch in range(num_epochs):
        model.train()
        train_loss, train_correct = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()
            
        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                val_loss += criterion(outputs, labels).item() * inputs.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
        
        t_loss = train_loss / len(train_loader.dataset)
        v_loss = val_loss / len(val_loader.dataset)
        t_acc = 100.0 * train_correct / len(train_loader.dataset)
        v_acc = 100.0 * val_correct / len(val_loader.dataset)
        
        history['train_loss'].append(t_loss)
        history['val_loss'].append(v_loss)
        history['train_acc'].append(t_acc)
        history['val_acc'].append(v_acc)
        
        print(f"Epoch {epoch+1:02d}/{num_epochs} | Train Loss: {t_loss:.4f} | Val Loss: {v_loss:.4f} | Train Acc: {t_acc:.2f}% | Val Acc: {v_acc:.2f}%")
        
        if v_loss < best_loss:
            best_loss = v_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered. No improvement for {patience} epochs.")
                break
                
    model.load_state_dict(best_model_wts)
    return model, history

def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            total_loss += criterion(outputs, labels).item() * inputs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(loader.dataset), 100.0 * correct / len(loader.dataset)

def run_vanilla_experiment_pipeline():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n--- Running Vanilla Experiment Pipeline on {device} ---")
    train_loader, val_loader, _ = get_dataloaders(aug_level=0)
    
    configs = [
        {'name': '1_Base',       'layers': [512, 256],      'lr': 1e-3},
        {'name': '2_Narrow',     'layers': [256, 128],      'lr': 1e-3},
        {'name': '3_Wide',       'layers': [1024, 512],     'lr': 1e-3},
        {'name': '4_Shallow',    'layers': [1024],          'lr': 1e-3},
        {'name': '5_Deep',       'layers': [512, 256, 128], 'lr': 1e-3},
        {'name': '6_Low_LR',     'layers': [512, 256],      'lr': 1e-4},
        {'name': '7_High_LR',    'layers': [512, 256],      'lr': 5e-3}
    ]
    
    final_summary = []
    plt.figure(figsize=(12, 7))

    for cfg in configs:
        print(f"\n{'='*50}\nEvaluating Vanilla Config: {cfg['name']}\n{'='*50}")
        model = VanillaMLP(hidden_layers=cfg['layers']).to(device)
        criterion = nn.CrossEntropyLoss().to(device)
        optimizer = optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=0)  # use cfg['lr'], not hardcoded
        
        start_time = time.time()
        _, hist = train_with_early_stopping(model, train_loader, val_loader, criterion, optimizer, num_epochs=30, patience=5, device=device)
        duration = time.time() - start_time
        
        plt.plot(hist['val_loss'], label=f"{cfg['name']} (Val Loss)", marker='o', markersize=4)
        final_summary.append({
            'Config_Name': cfg['name'], 'Hidden_Layers': str(cfg['layers']),
            'Hidden_Layers_list': cfg['layers'],  # stored as list to avoid eval() later
            'LR': cfg['lr'],
            'Best_Val_Loss': min(hist['val_loss']), 'Best_Val_Acc': max(hist['val_acc']),
            'Epochs': len(hist['val_loss']), 'Time_Sec': duration
        })

    plt.title('Validation Loss Convergence Trends - Vanilla MLP Search')
    plt.xlabel('Epochs')
    plt.ylabel('Cross Entropy Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('vanilla_results_comprehensive.png')
    
    print("\n### Vanilla Experiment Summary\n")
    for s in final_summary:
        print(f"| {s['Config_Name']} | {s['Hidden_Layers']} | {s['LR']} | {s['Best_Val_Loss']:.4f} | {s['Best_Val_Acc']:.2f}% |")

    # Return the best config (lowest val loss) to feed automatically into run_best_vanilla_model
    best = min(final_summary, key=lambda x: x['Best_Val_Loss'])
    print(f"\n>>> Best Vanilla Config: {best['Config_Name']} | Val Loss: {best['Best_Val_Loss']:.4f} | Val Acc: {best['Best_Val_Acc']:.2f}%")
    return {'name': best['Config_Name'], 'layers': best['Hidden_Layers_list'], 'lr': best['LR'], 'weight_decay': 0}

def run_micro_lr_search(winner_layers):
    """
    Part 2.1 follow-up: Focused LR search around the winning architecture.
    Tests 4 fine-grained LR values on [512, 256] to find the optimal convergence rate.
    Produces: vanilla_learning_rate_results_comprehensive.png
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n--- Running Micro-LR Search on {device} ---")
    train_loader, val_loader, _ = get_dataloaders(aug_level=0)

    micro_configs = [
        {'name': 'Ref_1e-4',    'lr': 1e-4},
        {'name': 'Micro_5e-5',  'lr': 5e-5},
        {'name': 'Micro_1e-5',  'lr': 1e-5},
        {'name': 'Micro_1e-6',  'lr': 1e-6},
    ]

    micro_summary = []
    plt.figure(figsize=(12, 7))

    for cfg in micro_configs:
        print(f"\n{'='*50}\nMicro-LR Config: {cfg['name']}\n{'='*50}")
        model = VanillaMLP(hidden_layers=winner_layers).to(device)
        criterion = nn.CrossEntropyLoss().to(device)
        optimizer = optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=0)

        _, hist = train_with_early_stopping(model, train_loader, val_loader, criterion, optimizer, num_epochs=30, patience=5, device=device)

        plt.plot(hist['val_loss'], label=f"{cfg['name']} (Val Loss)", marker='o', markersize=4)
        micro_summary.append({
            'name': cfg['name'], 'lr': cfg['lr'],
            'Best_Val_Loss': min(hist['val_loss']), 'Best_Val_Acc': max(hist['val_acc']),
            'Epochs': len(hist['val_loss'])
        })

    plt.title('Micro-LR Search: Validation Loss Convergence')
    plt.xlabel('Epochs')
    plt.ylabel('Cross Entropy Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('vanilla_learning_rate_results_comprehensive.png')
    plt.close()

    print("\n### Micro-LR Search Summary\n")
    for s in micro_summary:
        print(f"| {s['name']} | lr={s['lr']} | Val Loss: {s['Best_Val_Loss']:.4f} | Val Acc: {s['Best_Val_Acc']:.2f}% | Epochs: {s['Epochs']} |")

    # Return the best LR found
    best = min(micro_summary, key=lambda x: x['Best_Val_Loss'])
    print(f"\n>>> Best Micro-LR: {best['name']} | lr={best['lr']} | Val Loss: {best['Best_Val_Loss']:.4f}")
    return best['lr']


def run_best_vanilla_model(config, best_lr):
    """
    Re-trains the winning vanilla architecture with the best LR found in Micro-LR search.
    Produces: best_vanilla_learning_curves.png + prints test accuracy.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n--- Training the Optimal Vanilla MLP: {config['name']} | lr={best_lr} on {device} ---")
    train_loader, val_loader, test_loader = get_dataloaders(aug_level=0)

    model = VanillaMLP(hidden_layers=config['layers']).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=best_lr, weight_decay=0)
    
    best_model, hist = train_with_early_stopping(model, train_loader, val_loader, criterion, optimizer, num_epochs=30, patience=5, device=device)
    
    epochs = range(1, len(hist['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    ax1.plot(epochs, hist['train_loss'], label='Training Loss', marker='o', color='blue')
    ax1.plot(epochs, hist['val_loss'], label='Validation Loss', marker='s', color='orange')
    ax1.set_title('(a) Loss vs. Epochs')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(epochs, hist['train_acc'], label='Training Accuracy', marker='o', color='green')
    ax2.plot(epochs, hist['val_acc'], label='Validation Accuracy', marker='s', color='red')
    ax2.set_title('(b) Accuracy vs. Epochs')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('best_vanilla_learning_curves.png')
    print("Saved learning curves to 'best_vanilla_learning_curves.png'")
    
    test_loss, test_acc = evaluate_model(best_model, test_loader, criterion, device)
    print(f"\n*** Final Vanilla Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.2f}% ***")

# =============================================================================
# Part 2.2: Improved MLP - Automated Hyperparameter Search & Final Reporting
# =============================================================================
import random

class ImprovedMLP(nn.Module):
    def __init__(self, input_dim=3072, hidden_layers=[512, 256], num_classes=10, dropout_p=0.2, use_bn=True):
        super(ImprovedMLP, self).__init__()
        layers = []
        last_dim = input_dim
        for h_dim in hidden_layers:
            layers.append(nn.Linear(last_dim, h_dim))
            if use_bn: layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if dropout_p > 0: layers.append(nn.Dropout(dropout_p))
            last_dim = h_dim
        layers.append(nn.Linear(last_dim, num_classes))
        self.network = nn.Sequential(*layers)
        # Apply Kaiming Normal (He) initialization for ReLU networks
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.network(x.view(x.size(0), -1))

def run_automated_random_search(num_trials=15):
    """
    Executes an algorithmic search over the hyperparameter space to find the optimal model.
    Returns the configuration that achieved the highest Validation Accuracy.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting Random Search on: {device}")
    
    # Defining the search boundaries (Search Space)
    search_space = {
        'layers': [[512, 256], [1024, 512, 256], [512, 512, 512], [1024, 512, 256, 128]],
        'dropout': [0.1, 0.2, 0.3, 0.5],
        'lr': [1e-3, 5e-4, 1e-4],
        'batch_size': [64, 128, 256],
        'weight_decay': [1e-4, 1e-3],
        'augment': [0, 1, 2] 
    }
    
    all_results = []
    set_seed(42) # Ensuring reproducibility of the search process

    for trial in range(num_trials):
        config = {
            'name': f'Trial_{trial+1}',
            'layers': random.choice(search_space['layers']),
            'dropout': random.choice(search_space['dropout']),
            'lr': random.choice(search_space['lr']),
            'batch_size': random.choice(search_space['batch_size']),
            'weight_decay': random.choice(search_space['weight_decay']),
            'augment': random.choice(search_space['augment']),
            'use_bn': True,
            'epochs': 12 # Shorter training for search phase efficiency
        }
        
        print(f"\n--- {config['name']} --- Config: {config}")
        
        # Training using the general training function defined in 2.1
        train_loader, val_loader, _ = get_dataloaders(batch_size=config['batch_size'], aug_level=config['augment'])
        model = ImprovedMLP(hidden_layers=config['layers'], dropout_p=config['dropout'], use_bn=config['use_bn']).to(device)
        
        # Quick train to identify potential winners
        _, history = train_with_early_stopping(model, train_loader, val_loader, nn.CrossEntropyLoss(), 
                                               optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay']),
                                               num_epochs=config['epochs'], device=device)
        
        config['Final_Val_Acc'] = max(history['val_acc'])
        all_results.append(config)
        
    # Sort results to identify the winning configuration
    all_results.sort(key=lambda x: x['Final_Val_Acc'], reverse=True)
    
    print("\n### RANDOM SEARCH TOP RESULTS ###")
    for res in all_results[:5]:
        print(f"Trial: {res['name']} | Val Acc: {res['Final_Val_Acc']:.2f}% | Augment: {res['augment']}")

    return all_results[0]

#Another model running of chosen hyperparameters
def run_structured_hyperparameter_search():
    """
    Executes a scientific search over 6 strategic combinations.
    Tailored to test dependencies between capacity, regularization, and LR.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting Structured Hyperparameter Search on: {device}")
    
    # Each config tests a specific hypothesis about MLP generalization
    configs = [
        {'name': '1_Base_Balanced',   'layers': [512, 256, 128], 'dropout': 0.3, 'use_bn': True, 'lr': 1e-3, 'weight_decay': 1e-4, 'augment': 1},
        {'name': '2_Wide_HighDrop',   'layers': [1024, 512, 256], 'dropout': 0.5, 'use_bn': True, 'lr': 1e-3, 'weight_decay': 1e-4, 'augment': 0},
        {'name': '3_Augment_LowDrop', 'layers': [512, 256, 128], 'dropout': 0.1, 'use_bn': True, 'lr': 1e-3, 'weight_decay': 1e-4, 'augment': 1},
        {'name': '4_Holistic_Max',    'layers': [1024, 512, 256], 'dropout': 0.2, 'use_bn': True, 'lr': 5e-4, 'weight_decay': 1e-4, 'augment': 1},
        {'name': '5_Stable_Smooth',   'layers': [512, 256, 128], 'dropout': 0.2, 'use_bn': True, 'lr': 1e-4, 'weight_decay': 1e-3, 'augment': 1},
        {'name': '6_Extreme_Reg',     'layers': [1024, 512, 256], 'dropout': 0.5, 'use_bn': True, 'lr': 1e-3, 'weight_decay': 5e-4, 'augment': 1}
    ]
    
    results = []
    for cfg in configs:
        print(f"\n>>> Evaluating: {cfg['name']}")
        train_loader, val_loader, _ = get_dataloaders(batch_size=128, aug_level=cfg['augment'])
        model = ImprovedMLP(hidden_layers=cfg['layers'], dropout_p=cfg['dropout'], use_bn=cfg['use_bn']).to(device)
        
        # Use AdamW for all structured experiments
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        _, history = train_with_early_stopping(model, train_loader, val_loader, nn.CrossEntropyLoss(), optimizer, num_epochs=15, device=device)
        
        cfg['Final_Val_Acc'] = max(history['val_acc'])
        results.append(cfg)

    print("\n### Final Structured Search Summary ###\n")
    print("| # | Model Name | Val Acc (%) |")
    for i, r in enumerate(results):
        print(f"| {i+1} | {r['name']} | {r['Final_Val_Acc']:.2f}% |")

    # Return the best config (highest val acc) to feed automatically into train_and_evaluate_best_improved_model
    winner = max(results, key=lambda x: x['Final_Val_Acc'])
    print(f"\n>>> Best Improved Config: {winner['name']} | Val Acc: {winner['Final_Val_Acc']:.2f}%")
    return winner

def train_and_evaluate_best_improved_model(best_config):
    """
    Final Stage of Part 2.2:
    1. Re-trains the best config for more epochs.
    2. Evaluates on the Test Set.
    3. Saves weights to 'best_model.pth' for Part 3.
    4. Generates required Loss/Accuracy plots.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n--- Training Final Best Model: {best_config['name']} ---")
    
    # Increase epochs for full convergence in the final reporting
    best_config['epochs'] = 35 
    
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=best_config['batch_size'], aug_level=best_config['augment'])
    model = ImprovedMLP(hidden_layers=best_config['layers'], dropout_p=best_config['dropout'], use_bn=best_config['use_bn']).to(device)
    
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=best_config.get('lr', 1e-3), weight_decay=best_config['weight_decay'])
    
    # Full Training Loop
    best_model, history = train_with_early_stopping(model, train_loader, val_loader, criterion, optimizer, 
                                                   num_epochs=best_config['epochs'], device=device)
    
    # 1. Save Model Weights (MANDATORY for Part 3)
    torch.save(best_model.state_dict(), 'best_model.pth')
    print("\n[SUCCESS] Model saved to 'best_model.pth'")
    
    # 2. Test Set Evaluation
    test_loss, test_acc = evaluate_model(best_model, test_loader, criterion, device)
    print(f"Final Test Accuracy: {test_acc:.2f}% (Must be > 45%)")
    
    # 3. Generate Learning Curves
    epochs = range(1, len(history['val_loss']) + 1)
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title('Improved MLP: Loss vs Epochs'); plt.legend(); plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], label='Train Acc')
    plt.plot(epochs, history['val_acc'], label='Val Acc')
    plt.title('Improved MLP: Accuracy vs Epochs'); plt.legend(); plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('best_model_learning_curves.png')  # name matches the report reference
    print("Graphs saved to 'best_model_learning_curves.png'")

# =============================================================================
# Part 3: CIFAR10-Human Analysis
# =============================================================================
import numpy as np

def analyze_cifar10h_part1(model, test_dataset, true_labels, device, counts_path='cifar10h-counts.npy'):
    """
    Part 3.1: Mismatch Analysis (Conflict Samples)
    """
    # 1.a Extract the highest-voted human label
    counts = np.load(counts_path)
    human_labels = np.argmax(counts, axis=1)
    
    # 1.b Find indices where human consensus != true test label
    mismatch_indices = np.where(human_labels != true_labels)[0]
    num_mismatches = len(mismatch_indices)
    
    if num_mismatches != 79:
         print(f"Warning: Expected 79 mismatches, found {num_mismatches}")

    # 1.c Predict on the mismatched images
    mismatch_subset = Subset(test_dataset, mismatch_indices)
    mismatch_loader = DataLoader(mismatch_subset, batch_size=num_mismatches, shuffle=False)
    
    model.eval()
    with torch.no_grad():
        inputs, labels = next(iter(mismatch_loader))
        logits = model(inputs.to(device))
    
    # 1.d Compare predictions to true labels
    model_preds = torch.argmax(logits, dim=1).cpu().numpy()
    correct_vs_true = np.sum(model_preds == labels.numpy())

    # 1.e Compare predictions to human labels
    human_labels_subset = human_labels[mismatch_indices]
    correct_vs_human = np.sum(model_preds == human_labels_subset)
    
    # 1.f Visualization: GT vs Human Agreement
    agreements = [(correct_vs_true / num_mismatches) * 100, (correct_vs_human / num_mismatches) * 100]
    plt.figure()
    plt.bar(['Test Set (GT)', 'Human Subjects'], agreements, color=['blue', 'orange'])
    plt.ylabel('Agreement Percentage (%)')
    plt.title('3.1: Model Agreement on Conflict Samples')
    plt.savefig('part3_agreement_plot.png')
    plt.close()

    print(f"Part 3.1 - GT Agreement: {agreements[0]:.2f}%, Human Agreement: {agreements[1]:.2f}%")
    return mismatch_indices

def analyze_cifar10h_part2(model, test_loader, device, true_labels, probs_path='cifar10h-probs.npy'):
    """
    Part 3.2: Probability Correlation Analysis
    """
    model.eval()
    model_true_probs = []
    
    # 2.a Extract Model Softmax probabilities for the True Label
    with torch.no_grad():
        for inputs, labels in test_loader:
            logits = model(inputs.to(device))
            probs = torch.softmax(logits, dim=1)
            # Efficiently extract GT probabilities using vectorized indexing
            batch_probs = probs[torch.arange(labels.size(0)), labels]
            model_true_probs.extend(batch_probs.cpu().numpy())
            
    model_true_probs = np.array(model_true_probs)

    # 2.b Extract Human probabilities for the True Label
    human_probs_all = np.load(probs_path)
    human_true_probs = human_probs_all[np.arange(10000), true_labels]

    # 2.c Generate Scatter Plot
    plt.figure(figsize=(8, 8))
    plt.scatter(model_true_probs, human_true_probs, alpha=0.3, s=10, color='purple')
    plt.xlabel('Model Probability (Softmax)')
    plt.ylabel('Human Probability')
    plt.title('3.2: Probability Comparison for True Labels')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('part3_probability_scatter.png')
    plt.close()
    
    print("Part 3.2 - Probability scatter plot saved.")
    return model_true_probs, human_true_probs

def run_part_3():
    """Consolidated execution of Part 3.1 and Part 3.2"""
    import os
    if not os.path.exists('best_model.pth'):
        print("\n[INFO] best_model.pth not found. Training the best model from Part 2.2 first...")
        winner = {
            'name': '4_Holistic_Max', 'layers': [1024, 512, 256], 'dropout': 0.2,
            'use_bn': True, 'lr': 5e-4, 'batch_size': 128, 'weight_decay': 1e-4, 'augment': 1
        }
        train_and_evaluate_best_improved_model(winner)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n--- Running Part 3: Human Analysis on {device} ---")
    
    # Data Setup
    _, _, test_loader = get_dataloaders(batch_size=1000, aug_level=0)
    test_dataset = test_loader.dataset
    all_labels = []
    for _, labels in test_loader:
        all_labels.extend(labels.numpy())
    true_labels = np.array(all_labels)

    # Model Setup
    config = {'layers': [1024, 512, 256], 'dropout': 0.2, 'use_bn': True}
    model = ImprovedMLP(hidden_layers=config['layers'], dropout_p=config['dropout'], use_bn=config['use_bn']).to(device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device, weights_only=True))
    
    # Execution
    analyze_cifar10h_part1(model, test_dataset, true_labels, device)
    analyze_cifar10h_part2(model, test_loader, device, true_labels)

# =============================================================================
# Part 4: Bonus - Reaction Time Analysis
# =============================================================================
import pandas as pd
from scipy.stats import spearmanr

def analyze_reaction_times(model, test_loader, device, raw_csv_path='cifar10h-raw.csv'):
    """
    Part 4: Analyze correlation between human reaction time (RT) and model confidence.
    Includes outlier filtering and statistical correlation.
    """
    print("\n--- Running Part 4: Bonus - Reaction Time Analysis ---")
    
    # 1. Load and clean human reaction data
    raw_df = pd.read_csv(raw_csv_path)
    # Filter: remove attention checks, negative RTs, and extreme outliers (> 10 seconds)
    clean_df = raw_df[(raw_df['is_attn_check'] == 0) & 
                      (raw_df['reaction_time'] > 0) & 
                      (raw_df['reaction_time'] <= 10000)]
    
    # Aggregate: Calculate mean RT per image
    rt_stats = clean_df.groupby('cifar10_test_test_idx')['reaction_time'].mean().reset_index()
    rt_stats.columns = ['image_idx', 'avg_rt']
    
    # 2. Extract model softmax probabilities for ground truth labels
    model.eval()
    all_model_probs = []
    all_indices = []
    
    with torch.no_grad():
        current_idx = 0
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            
            # Get probability of the actual correct class
            true_class_probs = probs[torch.arange(len(labels)), labels]
            all_model_probs.extend(true_class_probs.cpu().numpy())
            all_indices.extend(range(current_idx, current_idx + len(labels)))
            current_idx += len(labels)

    model_data = pd.DataFrame({'image_idx': all_indices, 'model_prob': all_model_probs})
    
    # 3. Merge human RT data with model confidence data
    merged_data = pd.merge(rt_stats, model_data, on='image_idx')
    
    # 4. Calculate Spearman correlation
    s_corr, s_pvalue = spearmanr(merged_data['avg_rt'], merged_data['model_prob'])
    print(f"Spearman Correlation: {s_corr:.4f} (p-value: {s_pvalue:.4e})")
    
    # 5. Analyze "Hard" samples (Top 5% highest RT)
    threshold = merged_data['avg_rt'].quantile(0.95)
    hard_samples = merged_data[merged_data['avg_rt'] >= threshold]
    
    print(f"\nHardest Samples Analysis (RT >= {threshold:.2f}ms):")
    print(f"Mean Confidence (Hard): {hard_samples['model_prob'].mean():.4f}")
    print(f"Mean Confidence (Overall): {merged_data['model_prob'].mean():.4f}")
    
    # 6. Visualization with capped Y-axis for better visibility
    plt.figure(figsize=(10, 6))
    plt.scatter(merged_data['model_prob'], merged_data['avg_rt'], alpha=0.2, s=2, color='indigo')
    plt.ylim(0, 10000) # Capping Y-axis at 10 seconds to exclude noise
    plt.xlabel('Model Probability (True Label)')
    plt.ylabel('Avg Human Reaction Time (ms)')
    plt.title('Part 4: Model Confidence vs. Human Perceptual Difficulty')
    plt.grid(True, alpha=0.3)
    plt.savefig('part4_rt_correlation_final.png')
    plt.close()
    
    return merged_data

def run_full_pipeline():
    import os
    if not os.path.exists('best_model.pth'):
        print("\n[INFO] best_model.pth not found. Training the best model from Part 2.2 first...")
        winner = {
            'name': '4_Holistic_Max', 'layers': [1024, 512, 256], 'dropout': 0.2,
            'use_bn': True, 'lr': 5e-4, 'batch_size': 128, 'weight_decay': 1e-4, 'augment': 1
        }
        train_and_evaluate_best_improved_model(winner)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(42)
    
    # Load Best Model (Part 2.2)
    config = {'layers': [1024, 512, 256], 'dropout': 0.2, 'use_bn': True}
    model = ImprovedMLP(hidden_layers=config['layers'], dropout_p=config['dropout'], use_bn=config['use_bn']).to(device)
    model.load_state_dict(torch.load('best_model.pth', map_location=device, weights_only=True))
    
    # Get Data
    _, _, test_loader = get_dataloaders(batch_size=128, aug_level=0)
    
    # Run Bonus
    analyze_reaction_times(model, test_loader, device)

# =============================================================================
# Execution Block
# =============================================================================
if __name__ == '__main__':
    set_seed(42)

    # -------------------------------------------------------
    # Part 1: Exploratory Data Analysis
    # -------------------------------------------------------
    run_eda_pipeline()

    # -------------------------------------------------------
    # Part 2.1: Vanilla MLP
    # Step 1: Architecture search over 7 configurations (varying layers and LR)
    run_vanilla_experiment_pipeline()

    # Step 2: Focused Micro-LR search on the winning architecture [512, 256]
    # Tests 4 fine-grained LR values to find optimal convergence rate
    run_micro_lr_search(winner_layers=[512, 256])

    # Step 3: Final training of the best configuration found across both searches
    # Winner: architecture=[512, 256], lr=5e-5 (best from Micro-LR search)
    vanilla_winner = {'name': '6_Low_LR', 'layers': [512, 256], 'lr': 5e-5, 'weight_decay': 0}
    run_best_vanilla_model(vanilla_winner, best_lr=5e-5)

    # -------------------------------------------------------
    # Part 2.2: Improved MLP
    # Step 1 (optional): Random search over hyperparameter space - ran separately,
    # yielded lower accuracy than the structured search below. Uncomment to re-run:
    # run_automated_random_search()

    # Step 2: Structured search over 6 manually designed configurations
    run_structured_hyperparameter_search()

    # Step 3: Final training of the best configuration found in structured search
    # Winner: 4_Holistic_Max - best validation accuracy (59.00%) among all experiments
    improved_winner = {
        'name': '4_Holistic_Max', 'layers': [1024, 512, 256], 'dropout': 0.2,
        'use_bn': True, 'lr': 5e-4, 'batch_size': 128, 'weight_decay': 1e-4, 'augment': 1
    }
    train_and_evaluate_best_improved_model(improved_winner)

    # -------------------------------------------------------
    # Part 3: CIFAR10-Human Analysis
    # Requires best_model.pth saved by Part 2.2
    # -------------------------------------------------------
    run_part_3()

    # -------------------------------------------------------
    # Part 4 (Bonus): Reaction Time Analysis
    # Requires 'cifar10h-raw.csv' in the working directory.
    # Download from: https://github.com/jcpeterson/cifar-10h
    # -------------------------------------------------------
    run_full_pipeline()
    # -------------------------------------------------------