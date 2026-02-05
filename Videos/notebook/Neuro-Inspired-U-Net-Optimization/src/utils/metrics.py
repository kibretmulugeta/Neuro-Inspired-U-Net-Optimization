import numpy as np
import cv2
from sklearn.metrics import confusion_matrix


EPS = 1e-7


def dice_coefficient(y_true, y_pred):
    y_true = y_true.astype(np.float32)
    y_pred = y_pred.astype(np.float32)

    intersection = np.sum(y_true * y_pred)
    return (2. * intersection + EPS) / (np.sum(y_true) + np.sum(y_pred) + EPS)


def iou_score(y_true, y_pred):
    y_true = y_true.astype(np.bool_)
    y_pred = y_pred.astype(np.bool_)

    intersection = np.logical_and(y_true, y_pred)
    union = np.logical_or(y_true, y_pred)

    return np.sum(intersection) / (np.sum(union) + EPS)


def precision_recall(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))

    precision = tp / (tp + fp + EPS)
    recall = tp / (tp + fn + EPS)

    return precision, recall


def specificity(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))

    return tn / (tn + fp + EPS)


def pixel_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def hausdorff_distance(y_true, y_pred):
    y_true = y_true.astype(np.uint8)
    y_pred = y_pred.astype(np.uint8)

    contours_true, _ = cv2.findContours(y_true, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_pred, _ = cv2.findContours(y_pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours_true) == 0 or len(contours_pred) == 0:
        return np.inf

    max_dist = 0
    for p in contours_true[0]:
        min_dist = np.min(np.linalg.norm(contours_pred[0] - p, axis=2))
        max_dist = max(max_dist, min_dist)

    return max_dist


def compute_all_metrics(y_true, y_pred):
    metrics = {}
    metrics["dice"] = dice_coefficient(y_true, y_pred)
    metrics["iou"] = iou_score(y_true, y_pred)

    p, r = precision_recall(y_true, y_pred)
    metrics["precision"] = p
    metrics["recall"] = r
    metrics["specificity"] = specificity(y_true, y_pred)
    metrics["pixel_accuracy"] = pixel_accuracy(y_true, y_pred)

    try:
        metrics["hausdorff"] = hausdorff_distance(y_true, y_pred)
    except:
        metrics["hausdorff"] = np.inf

    return metrics
