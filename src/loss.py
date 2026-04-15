import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SubCenterArcMarginProduct(nn.Module):
    """
    Реализация Sub-center ArcFace (Additive Angular Margin Loss с несколькими центрами).
    
    В отличие от классического ArcFace, который стягивает все эмбеддинги одного класса 
    к единому центру, эта версия создает заданное количество k независимых центров 
    для каждого класса. При расчете лосса эмбеддинг притягивается только к ближайшему 
    из этих k центров. 
    
    Это делает модель невероятно устойчивой к шумным данным и мультимодальным 
    распределениям внутри одного класса (например, когда в данных есть и чистая 
    студийная запись, и запись с сильным искажением от телефона для одного диктора).

    Аргументы:
        in_features (int): Размерность входного эмбеддинга.
        out_features (int): Количество уникальных классов (дикторов) в обучающей выборке.
        k (int, опционально): Количество саб-центров для каждого диктора. По умолчанию 3.
        s (float, опционально): Масштабирующий фактор для гиперсферы. По умолчанию 30.0.
        m (float, опционально): Угловая маржа в радианах, которая добавляется 
            к углу истинного класса для "раздвигания" кластеров. По умолчанию 0.50.
    """
    def __init__(self, in_features, out_features, k=3, s=30.0, m=0.50):
        """
        Sub-center ArcFace
        k: количество саб-центров для каждого диктора
        """
        super(SubCenterArcMarginProduct, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k = k
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features * k, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, input, label):
        """
        Прямой проход для вычисления модифицированных логитов с учетом саб-центров и маржи.

        Аргументы:
            input (torch.Tensor): Батч извлеченных эмбеддингов размерностью (batch_size, in_features).
            label (torch.Tensor): Батч истинных меток классов размерностью (batch_size,).

        Возвращает:
            torch.Tensor: Масштабированные логиты размерностью (batch_size, out_features), 
            готовые для передачи в стандартный torch.nn.CrossEntropyLoss().
        """
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        cosine = cosine.view(-1, self.out_features, self.k)
        cosine, _ = torch.max(cosine, dim=2)
        
        cosine = torch.clamp(cosine, min=-1.0 + 1e-7, max=1.0 - 1e-7)

        sine = torch.sqrt(1.0 - torch.pow(cosine, 2).clamp(0, 1))
        phi = cosine * math.cos(self.m) - sine * math.sin(self.m)
        
        one_hot = torch.zeros(cosine.size(), device=input.device)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)
        
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return output * self.s