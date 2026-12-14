#!/usr/bin/env python
# coding: utf-8

# ### Marius Casamian 
# ### Objectifs: Probleme de classification binaire, demande de prêt approuvé ou non
# ### Compte-Rendu en pièce jointe dans le projet

# In[1]:


get_ipython().system('pip install torch --extra-index-url https://download.pytorch.org/whl/cu117')


# In[3]:


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
from torch import nn


# In[5]:



df = pd.read_csv('/home/m1000/Bureau/playground-series-s4e10/train.csv')

del df['id']
assert set(df['loan_status'].unique()) == {0,1}, "La cible doit être strictement binaire."
missing_percentage = df.isnull().sum() * 100 / len(df)
print(f"The missing_percentage is around: {missing_percentage}\n")


# In[7]:


unique = df.nunique().sort_values()
unique_values = df.apply(lambda x: x.unique())
result = pd.DataFrame({
    'Number of Unique Values': unique, 
    'Unique Values': unique_values
})
result


# In[9]:


plt.figure(figsize=(20, 12))
sns.heatmap(
    df.corr(numeric_only=True), 
    cmap="viridis", 
    annot=True, 
    linewidths=.6, 
    cbar=False
)
plt.xticks(rotation=60, size=10)
plt.yticks(size=10)
plt.title('Analysis of Correlations', size=20)
plt.tight_layout()
plt.show()


# In[11]:


loan_status_distribution = df['loan_status'].value_counts(normalize=True).reset_index()
loan_status_distribution.columns = ['loan_status', "proportion"]
fig = sns.barplot(
    data = loan_status_distribution,
    x='loan_status',
    y='proportion',
)


# In[13]:


categorical_columns = [
    'person_home_ownership', 
    'loan_intent', 
    'loan_grade', 
    'cb_person_default_on_file'
]

for column in categorical_columns:
    value_counts = df[column].value_counts().reset_index()
    value_counts.columns = [column, 'Count']

    plt.figure(figsize=(6,4))
    ax = sns.barplot(
        data=value_counts,
        x=column,
        y='Count'
    )
    ax.set_title(f"Distribution de {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    plt.xticks(rotation=45)

    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f'{int(height)}',
                    xy=(p.get_x() + p.get_width()/2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()


# In[15]:


home_ownership_dist = df.groupby('person_home_ownership')['loan_status'].value_counts(normalize=True).unstack().fillna(0)
home_ownership_dist = home_ownership_dist.applymap(lambda x: f"{x * 100:.2f}%")
print(home_ownership_dist)


# In[17]:


numerical_cols = [col for col in df.select_dtypes(include=['float64', 'int64']).columns if col != 'loan_status']
plt.figure(figsize=(15, len(numerical_cols) * 4))
for i, col in enumerate(numerical_cols, 1):
    plt.subplot(len(numerical_cols), 1, i)
    sns.histplot(df[col], kde=True, bins=30, color='blue')
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
plt.tight_layout()
plt.show()


# In[19]:


plt.figure(figsize=(15, len(numerical_cols) * 3))
palette = sns.color_palette("viridis", len(numerical_cols))
for i, (col, color) in enumerate(zip(numerical_cols, palette), 1):
    plt.subplot(len(numerical_cols), 1, i)
    sns.boxplot(x=df[col], color=color)
    plt.title(f'Box Plot for {col}')
    plt.tight_layout()
plt.show()


# ## Pre-processing

# ##### 1) Supression des outliers

# In[21]:


def outliers_iqr(df, cols, factor=1.5):
    """
    Limite les outliers à des seuils basés sur la méthode IQR.
    :param df: DataFrame original
    :param cols: Liste des colonnes numériques où appliquer la méthode
    :param factor: Multiplicateur pour définir les limites (par défaut 1.5)
    :return: DataFrame avec les outliers plafonnés
    """
    capped_df = df.copy() 
    for col in cols:
        Q1 = capped_df[col].quantile(0.25)
        Q3 = capped_df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        capped_df[col] = capped_df[col].clip(lower=lower_bound, upper=upper_bound)

    return capped_df

    
# Supposons que df est votre DataFrame original et numerical_cols vos colonnes numériques
df = outliers_iqr(df, numerical_cols, factor=3.0)

#fonction qui servira à afficher les nouveaux boxplots sans les outliers
def boxplotNum(dataframe, cols):
    plt.figure(figsize=(15, len(cols) * 3))
    for i, col in enumerate(cols, 1):
        plt.subplot(len(cols), 1, i)
        sns.boxplot(x=dataframe[col])
        plt.title(f'Box Plot for {col}')
    plt.tight_layout()
    plt.show()


# ##### 2)Encodage et Min-Max Normalisation

# In[23]:


print(df['loan_grade'].unique())
grade_mapping = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
df['loan_grade'] = df['loan_grade'].map(grade_mapping)

categorical_columns = [
    'person_home_ownership', 
    'loan_intent', 
    'cb_person_default_on_file'
]

df_encoded = pd.get_dummies(df, columns=categorical_columns, drop_first=True)
y = df_encoded['loan_status'].astype(np.float32).values
X = df_encoded.drop('loan_status', axis=1).astype(np.float32).values
df_encoded.head()
print(df_encoded.dtypes)


# In[25]:


X_before_norm = X.copy()

X_min = X.min(axis=0)
X_max = X.max(axis=0)
X = (X - X_min) / (X_max - X_min + 1e-8)

plt.figure(figsize=(16, 6))
for i, col in enumerate(range(X_before_norm.shape[1]), start=1):
    if i > 5:
        break
    plt.subplot(1, 5, i)
    plt.hist(X_before_norm[:, col], bins=30, alpha=0.7, label='Avant Normalisation')
    plt.title(f"Feature {col} (Avant)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(16, 6))
for i, col in enumerate(range(X.shape[1]), start=1):
    if i > 5:
        break
    plt.subplot(1, 5, i)
    plt.hist(X[:, col], bins=30, alpha=0.7, label='Après Normalisation')
    plt.title(f"Feature {col} (Après)")
plt.tight_layout()
plt.show()


# In[27]:


pos_indices = np.where(y == 1)[0]
neg_indices = np.where(y == 0)[0]
min_count = min(len(pos_indices), len(neg_indices))
np.random.seed(42)
chosen_pos = np.random.choice(pos_indices, size=min_count, replace=False)
chosen_neg = np.random.choice(neg_indices, size=min_count, replace=False)
balanced_indices = np.concatenate([chosen_pos, chosen_neg])
np.random.shuffle(balanced_indices)
X_balanced = X[balanced_indices]
y_balanced = y[balanced_indices]


# In[29]:


boxplotNum(df, numerical_cols)


# ##### exemple avant/après équilibrage

# In[31]:


original_pos_count = (y == 1).sum()
original_neg_count = (y == 0).sum()

balanced_pos_count = (y_balanced == 1).sum()
balanced_neg_count = (y_balanced == 0).sum()

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.bar(['Classe 0', 'Classe 1'], [original_neg_count, original_pos_count], color=['blue', 'orange'])
plt.title("Répartition des classes (Original)")
plt.ylabel("Nombre d'exemples")

plt.subplot(1, 2, 2)
plt.bar(['Classe 0', 'Classe 1'], [balanced_neg_count, balanced_pos_count], color=['blue', 'orange'])
plt.title("Répartition des classes (Équilibré)")
plt.ylabel("Nombre d'exemples")

plt.tight_layout()
plt.show()


# In[33]:


n_samples = X_balanced.shape[0]
train_size = int(0.8 * n_samples)
indices = np.random.permutation(n_samples)
train_indices = indices[:train_size]
val_indices = indices[train_size:]

X_train, y_train = X_balanced[train_indices], y_balanced[train_indices]
X_val, y_val = X_balanced[val_indices], y_balanced[val_indices]


# In[35]:


class_counts = np.bincount(y_balanced.astype(int))
neg_count = class_counts[0]
pos_count = class_counts[1] if len(class_counts) > 1 else 1
pos_weight = torch.tensor([neg_count / (pos_count + 1e-8)], dtype=torch.float32)


# ### Pipeline et implémentation des modèles

# ##### Définitions des deux modèles 

# In[37]:


class SimpleMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    def forward(self, x):
        return self.linear(x)


# ##### Métriques AUC/ROC et accuracy

# In[39]:


def accuracy(y_logits, y_true):
    probs = torch.sigmoid(y_logits)
    preds = (probs >= 0.5).float()
    return (preds == y_true).float().mean()

def compute_roc_auc(y_true, y_score):
    order = np.argsort(y_score)[::-1]
    y_true = y_true[order]
    y_score = y_score[order]

    pos = (y_true == 1).sum()
    neg = (y_true == 0).sum()

    TP, FP = 0, 0
    tpr_vals = [0.0]
    fpr_vals = [0.0]

    for i in range(y_true.shape[0]):
        if y_true[i] == 1:
            TP +=1
        else:
            FP +=1
        tpr_vals.append(TP / pos if pos > 0 else 0)
        fpr_vals.append(FP / neg if neg > 0 else 0)

    auc=0.0
    for i in range(1, len(tpr_vals)):
        auc += (fpr_vals[i]-fpr_vals[i-1])*(tpr_vals[i]+tpr_vals[i-1])/2.0
    return auc


# ##### Entrainement

# In[41]:


def train_model(model, X, y, pos_weight, epochs=100, batch_size=64, lr=1e-3, l2_lambda=1e-4):
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    best_auc = 0.0
    
    epoch_list = []
    loss_list = []
    auc_list = []
    acc_list = []
    
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(X_tensor.size(0))
        epoch_loss = 0.0
        for i in range(0, X_tensor.size(0), batch_size):
            idx = permutation[i:i+batch_size]
            batch_X, batch_y = X_tensor[idx], y_tensor[idx]

            optimizer.zero_grad()
            out = model(batch_X)

            l2_norm = sum(p.pow(2.0).sum() for p in model.parameters())
            loss = criterion(out, batch_y) + l2_lambda * l2_norm

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        model.eval()
        with torch.no_grad():
            train_out = model(X_tensor)
            train_acc = accuracy(train_out, y_tensor).item()
            train_probs = torch.sigmoid(train_out).numpy().squeeze()
            train_auc = compute_roc_auc(y_tensor.numpy().squeeze(), train_probs)

        if train_auc > best_auc:
            best_auc = train_auc

        epoch_list.append(epoch+1)
        loss_list.append(epoch_loss)
        auc_list.append(train_auc)
        acc_list.append(train_acc)

        print(f"Epoch {epoch+1}/{epochs}, "
              f"Train Loss: {epoch_loss:.4f}, "
              f"Train Acc: {train_acc*100:.2f}%, "
              f"Train AUC: {train_auc:.4f}")

    print("Meilleure AUC obtenue sur le train:", best_auc)
    return epoch_list, loss_list, auc_list, acc_list, best_auc


# In[43]:


input_dim = X_balanced.shape[1]

print("=== Entraînement du modèle de régression logistique (rééquilibré) ===")
lr_model = LogisticRegressionModel(input_dim)
lr_epochs, lr_loss, lr_auc, lr_acc, lr_best_auc = train_model(lr_model, X_balanced, y_balanced, pos_weight, epochs=100)

print("\n=== Entraînement du modèle MLP (rééquilibré) ===")
mlp_model = SimpleMLP(input_dim)
mlp_epochs, mlp_loss, mlp_auc, mlp_acc, mlp_best_auc = train_model(mlp_model, X_balanced, y_balanced, pos_weight, epochs=100)


# In[45]:


plt.figure(figsize=(8,6))
plt.plot(lr_epochs, lr_loss, label='Logistic Regression Loss')
plt.plot(mlp_epochs, mlp_loss, label='MLP Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Convergence - Loss')
plt.legend()
plt.show()

plt.figure(figsize=(8,6))
plt.plot(lr_epochs, lr_auc, label='Logistic Regression AUC')
plt.plot(mlp_epochs, mlp_auc, label='MLP AUC')
plt.xlabel('Epochs')
plt.ylabel('AUC')
plt.title('Convergence - AUC')
plt.legend()
plt.show()



# In[47]:


best_lr = None
best_lr_auc = 0.0

for lr_test in [1e-2, 1e-3, 1e-4]:
    print(f"Test LR = {lr_test}")
    temp_model = SimpleMLP(input_dim)
    _, _, _, _, auc_val = train_model(temp_model, X_balanced, y_balanced, pos_weight, epochs=50, lr=lr_test)
    if auc_val > best_lr_auc:
        best_lr_auc = auc_val
        best_lr = lr_test

print(f"Meilleur LR trouvé : {best_lr} avec AUC = {best_lr_auc}")


# ### Kaggle Soumission

# In[49]:



df_test = pd.read_csv('/home/m1000/Bureau/playground-series-s4e10/test.csv')
test_ids = df_test['id']
del df_test['id']

df_test['loan_grade'] = df_test['loan_grade'].map(grade_mapping)

test_encoded = pd.get_dummies(df_test, columns=categorical_columns, drop_first=True)

train_cols = df_encoded.drop('loan_status', axis=1).columns
for col in train_cols:
    if col not in test_encoded.columns:
        test_encoded[col] = 0
test_encoded = test_encoded[train_cols]

X_test = test_encoded.values.astype(np.float32)
X_test = (X_test - X_min) / (X_max - X_min + 1e-8)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

mlp_model.eval()
with torch.no_grad():
    logits = mlp_model(X_test_tensor)
    probs = torch.sigmoid(logits).numpy().squeeze()

predictions = (probs >= 0.5).astype(int)

submission = pd.DataFrame({
    'id': test_ids,
    'loan_status': predictions
})

submission.to_csv('submission.csv', index=False)

print("Fichier de soumission 'submission.csv' généré.")


#Suite sur le NEF


# ### FIN/Merci, Bilan disponible dans le dossier joint pour des analyses plus précises, questions: marius.casamian@etu.unice.fr
