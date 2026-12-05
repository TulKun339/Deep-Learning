# exp8 的小工具：CTC 贪心解码 + 编辑距离（算 CER）


def greedy_decode(ids, blank=0):
    """把逐帧 argmax 序列 -> 字符序列：合并重复帧、去掉 blank"""
    out = []
    prev = blank
    for i in ids:
        if i != blank and i != prev:
            out.append(i)
        prev = i
    return out


def edit_distance(a, b):
    """标准 Levenshtein 距离，用来算字符错误率 CER"""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
