def quick_sort(arr, left, right):
    """
    快速排序主函数
    :param arr: 待排序的列表
    :param left: 排序区间的左边界索引
    :param right: 排序区间的右边界索引
    """
    # 递归终止条件：左边界 >= 右边界，说明区间只有一个元素或为空，无需排序
    if left >= right:
        return

    # 1. 选择基准值 + 分区操作，得到基准值最终的索引位置
    pivot_index = partition(arr, left, right)

    # 2. 递归排序基准值左侧的子数组（比基准值小的元素）
    quick_sort(arr, left, pivot_index - 1)

    # 3. 递归排序基准值右侧的子数组（比基准值大的元素）
    quick_sort(arr, pivot_index + 1, right)


def partition(arr, left, right):
    """
    分区函数：将数组按基准值划分，左侧小、右侧大
    :param arr: 待分区的列表
    :param left: 分区区间左边界
    :param right: 分区区间右边界
    :return: 基准值最终的索引位置
    """
    # 选择区间最右侧的元素作为基准值 pivot
    pivot = arr[right]

    # i 是分区的分界点：i 左侧的元素都 <= pivot，初始为 left - 1
    i = left - 1

    # 遍历区间内除基准值外的所有元素
    for j in range(left, right):
        # 如果当前元素 <= 基准值，需要放到左分区
        if arr[j] <= pivot:
            i += 1  # 分界点右移一位
            arr[i], arr[j] = arr[j], arr[i]  # 交换元素，将当前元素放到左分区

    # 遍历结束后，将基准值放到分界点的下一个位置（最终正确位置）
    arr[i + 1], arr[right] = arr[right], arr[i + 1]

    # 返回基准值的最终索引
    return i + 1


# ------------------- 测试代码 -------------------
if __name__ == "__main__":
    # 定义待排序的数组
    test_arr = [5, 2, 9, 1, 5, 6, 3]
    print("排序前：", test_arr)

    # 调用快速排序（初始左边界0，右边界为数组长度-1）
    quick_sort(test_arr, 0, len(test_arr) - 1)

    print("排序后：", test_arr)


