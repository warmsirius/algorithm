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
