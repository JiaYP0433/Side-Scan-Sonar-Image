import os
import cv2
import numpy as np
import scipy.integrate as integrate
from scipy.ndimage import maximum_filter


def integrand(x):
    return np.exp(-x**2)


integrand_result0 = integrate.quad(integrand, -1., 1.)[0] / (2 * np.pi) ** 0.5
integrand_result1 = integrate.quad(integrand, 0.5, 1.5)[0] / (2 * np.pi) ** 0.5
int_thres = integrand_result1 / integrand_result0


def retinex_correct(img, A=255 * 0.36, arfa=15):
    trans_windows = (max(int(np.ceil(img.shape[0] / 20) // 2 * 2 - 1), 3),
                     max(int(np.ceil(img.shape[1] / 20) // 2 * 2 - 1), 3))
    trans_image = cv2.GaussianBlur(img, trans_windows, 0) + 1e-5
    valid_image = A * img / (trans_image + arfa)

    return valid_image


def rugged_seafloor_correct(img, A=255 * 0.36, c=0.2):
    trans_windows = (max(int(np.ceil(img.shape[0] / 20) // 2 * 2 - 1), 3),
                     max(int(np.ceil(img.shape[1] / 20) // 2 * 2 - 1), 3))
    max_filtered_image = maximum_filter(img, size=trans_windows)
    mask = (img / max_filtered_image) < c
    median_value = np.median(img.astype(np.float64))
    trans_image = mask * median_value + (1 - mask) * img
    trans_image = cv2.GaussianBlur(trans_image.astype(np.uint8), trans_windows, 0) + 1e-5
    valid_image = A * img / (trans_image + 1)

    return valid_image


def hist_gray_correct(img, s=20, mean=0.36, k_shallow=0.05, k_high=0.05):
    # 计算灰度分布直方图，估计出灰度期望
    histogram = np.histogram(denoised_image.ravel(), bins=s, range=(0, 255))[0]
    # 范围限制
    inf_hist = 2
    sup_hist = int(s * 0.8)
    mn_hist = int(np.argmax(histogram[inf_hist:sup_hist]) + inf_hist)
    # 预判背景区下界
    inf_back = min(mn_hist * 255 / s, 255 * 0.6)
    # 预判背景区上界
    si = mn_hist
    while si <= 12:
        si = si + 1
        if (histogram[si] / histogram[mn_hist]) < int_thres:
            break
        else:
            continue
    sup_back = min((si + 1) * 255 / s, 255 * 0.6)
    # mean_gray = float(np.sum(denoised_image * (denoised_image > inf_back) * (denoised_image <= sup_back)) /
    #                   np.sum((denoised_image > inf_back) * (denoised_image <= sup_back)))
    histogram0 = np.histogram(denoised_image.ravel(), bins=256, range=(0, 255))[0]
    mean_gray2 = int(np.argmax(histogram0[int(np.floor(inf_back)):int(np.floor(sup_back + 1))]) + int(np.floor(inf_back)))

    # 从灰度分布直方图重，估计出阴影区上界
    left_gray = float(histogram0[mean_gray2] * np.exp(-1))
    ii = int(np.floor(inf_back))
    while ii > 6:
        if histogram0[ii] < left_gray:
            if (histogram0[ii] * 1.05) > histogram0[ii - 1]:
                ii = ii - 1
                continue
            else:
                break
        else:
            ii = ii - 1
            continue
    sup_shallow = min(max(ii, 6), 255 * 0.15)
    sup_shallow = int(np.ceil((np.argmax(histogram0[:int(sup_shallow)]) + sup_shallow) / 2))
    shallow_mask = denoised_image <= sup_shallow

    # 估计高亮区下界
    inf_high = 255 * 0.85
    high_mask = denoised_image > inf_high
    background_mask = (shallow_mask + high_mask) == 0

    # 通过传输估计复原图
    trans_windows = (max(int(np.ceil(denoised_image.shape[0] / 20) // 2 * 2 - 1), 3),
                     max(int(np.ceil(denoised_image.shape[1] / 20) // 2 * 2 - 1), 3))
    un_image = np.clip(denoised_image, None, sup_shallow)
    valid_image = denoised_image - un_image
    trans_image = background_mask * np.clip(valid_image, None, sup_back) + \
        (shallow_mask + high_mask) * sup_back
    trans_image = cv2.GaussianBlur(trans_image, trans_windows, 0) + 1e-5
    valid_image = valid_image / trans_image
    valid_image = np.clip(valid_image, None, inf_high / sup_back)

    # 校正
    m1 = 1 / valid_image.max()
    m2 = (mean - k_shallow) / (1. - k_shallow - k_high)
    ga = np.log(m2) / np.log(m1)
    valid_image = (((valid_image * m1) ** ga) * (1. - k_high - k_shallow) + k_shallow) * background_mask + \
                  (denoised_image / sup_shallow * k_shallow) * shallow_mask + \
                  ((denoised_image - inf_high) / (255 - inf_high) * k_high + (1 - k_high)) * high_mask
    valid_image = (valid_image * 255.).astype(np.uint8)
    valid_image = cv2.medianBlur(valid_image, 3)

    return valid_image


if __name__ == '__main__':
    ori_folder = 'data/original/input'
    mode = 'histc'    # 'retinex' 'rugged' 'histc'
    target_folder = 'data/{}'.format(mode)
    for filename in os.listdir(ori_folder):
        print(filename)

        img_path = ori_folder + '/' + filename
        output_path = target_folder + '/' + filename

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.normalize(img, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        t = 7  # 邻域窗口   7
        searchWindowSize = 21  # 搜索窗口大小    21
        strength = 10  # 降噪程度
        denoised_image = cv2.fastNlMeansDenoising(
            img, None, h=strength, templateWindowSize=t, searchWindowSize=searchWindowSize)

        if mode == 'retinex':
            valid_image = retinex_correct(denoised_image)
        elif mode == 'rugged':
            valid_image = rugged_seafloor_correct(denoised_image)
        else:
            valid_image = hist_gray_correct(denoised_image)

        cv2.imwrite(output_path, valid_image.astype(np.uint8))
