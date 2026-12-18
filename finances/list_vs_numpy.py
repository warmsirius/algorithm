"""列表和numpy性能对比"""

# ======================普通列表======================
import random
from functools import reduce

I = 5000
%time mat = [[random.gauss(0, 1) for _ in range(I)] for _ in range(I)] # 3.13s
# 先计算每一行的，相当于flatten，然后再计算行的累加
%time reduce(lambda x, y: x+y, [reduce(lambda x, y: x + y, row) for row in mat]) # 411ms



# ======================Numpy======================
import numpy as np

%time mat = np.random.standard_normal((I, I)) # 314ms，差不多100倍
%time mat.sum() # 14.7ms
