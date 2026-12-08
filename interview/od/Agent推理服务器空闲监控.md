## 题目：Agent推理服务器空闲监控
Agent 推理平台部署了 N 个 GPU 服务器节点用于大模型推理。平台按时间片监控每个服务器的负载情况（正在处理的请求数），负载为 0 表示该服务器在该时间片处于空闲状态。
给定每个服务器在 m 个时间片的负载数据，以及 q 个查询，每个查询格式为 [t,k]，用于查询：在时间片 t 时，有多少服务器的连续空闲时长 ≥k（从时间片 t 往前数连续负载为 0 的时间片个数）。
连续空闲时长定义：从时间片 t 往前数，连续负载为 0 的时间片个数（含 t 本身）。

输入：
- n：整数，服务器数量，1≤n≤500；
- m：整数，时间片数量，1≤m≤500；
- loads：n×m 二维列表，loads[i][j] 表示服务器 i 在时间片 j 的负载（0 表示空闲，正数表示忙碌），0≤loads[i][j]≤1000；
- q：整数，查询数量；
- queries：二维列表 [[t,k],…]，查询时间片 t 时连续空闲 ≥k 的服务器数。
查询参数满足 0≤t<m，1≤k≤m。

输出：
- 返回长度为 q 的列表，第 i 项为第 i 个查询的答案。


## 思路
* 1、设计一张二维表count，count[t][s]: 在t时间点，恰好空闲了s个时间点的服务器有多少台
    * t范围：时间点 ，范围 0~m-1
    * s范围：连续空闲长度，范围 0～m，一台服务器最多连续空闲m个时间点，所以列到m+1，下标是0~m
* 2、逐台服务器扫描，填count表
    * 每台服务器维护一个变量：streak：当前连续空闲长度，初始为0
    * 当前负载为0，streak+=1，count[t][streak]+=1
    * 当前负载非0（>0），streak=0
* 3、做后缀和，把恰好变成至少，然后O(1)查询
    * 对每个时间点t，从右往左做后缀和，count[t][k]=count[t][k]+count[t][k+1](k从m-1到1）

### 注意点⚠️：
* 1、列数必须开到 m + 1
    * 一台服务器可能从时刻 0 到 m-1 全程空闲，连续长度最大是 m。
    * 如果只开到 m，下标会越界。
* 2、忙碌后streak必须清零
* 3、后缀和方向必须从大到小


## 复杂度
时间复杂度：O(nm + m² + q)
空间复杂度：O(m²)   （若计返回结果则为 O(m² + q)）

## 代码
```python
class Solution:
    def countIdleServers(self, n, m, loads, q, queries):
        # count[t][k]: 在t时刻，连续空闲时长恰好为k的服务器数量
        count = [[0] * (m + 1) for _ in range(m)]

        # 初始化count
        for row in loads:
            streak = 0
            for t, load in enumerate(row):
                if load == 0:
                    streak += 1
                    count[t][streak] += 1
                else:
                    streak = 0

        # 做后缀和将恰好变成至少，注意0列不需要计算
        for row in count:
            for k in range(m-1, 0, -1):
                row[k] += row[k + 1]

        return [count[t][k] for t, k in queries]


if __name__ == "__main__":
    def brute(n, m, loads, queries):
        out = []
        for t, k in queries:
            c = 0
            for row in loads:
                j = 0
                while j < k and t - j >= 0 and row[t - j] == 0:
                    j += 1
                c += j >= k
            out.append(c)
        return out

    sol = Solution()
    # 手工用例：中途忙碌打断、streak=m、t处非0
    assert sol.countIdleServers(1, 6, [[0, 0, 5, 0, 0, 0]], 4,
                                [[5, 2], [5, 3], [5, 4], [2, 2]]) == [1, 1, 0, 0]
    assert sol.countIdleServers(2, 3, [[0, 0, 0], [1, 0, 0]], 1, [[2, 3]]) == [1]
    assert sol.countIdleServers(1, 1, [[3]], 1, [[0, 1]]) == [0]
    assert sol.countIdleServers(1, 1, [[0]], 1, [[0, 1]]) == [1]

    # 随机对拍暴力解
    import random
    for _ in range(200):
        n, m = random.randint(1, 8), random.randint(1, 8)
        loads = [[random.randint(0, 3) for _ in range(m)] for _ in range(n)]
        queries = [[random.randrange(m), random.randint(1, m)] for _ in range(5)]
        assert sol.countIdleServers(n, m, loads, len(queries), queries) \
            == brute(n, m, loads, queries)
    print("all tests passed")
```