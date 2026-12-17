"""Small, regularized class-bias calibration; never fit on final-test labels."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import precision_recall_fscore_support


def apply_calibration(probabilities, parameters):
    p = np.asarray(probabilities, dtype=float)
    if (p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any()
            or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-7, rtol=0)):
        raise ValueError('Invalid calibration probabilities')
    temperature = float(parameters['temperature'])
    bias = np.asarray(parameters['class_bias'], dtype=float)
    if temperature <= 0 or not np.isfinite(temperature) or bias.shape != (p.shape[1],) or not np.isfinite(bias).all():
        raise ValueError('Invalid calibration parameters')
    return softmax(np.log(np.clip(p, 1e-12, 1))/temperature + bias, axis=1)


def fit_calibration(y, probabilities, regularization=0.01, sample_weight=None):
    """Fit only the supplied calibration split; class-dependent offsets can
    change class decisions whereas a single temperature cannot.
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(y, dtype=int)
    if p.ndim != 2:
        raise ValueError('Invalid calibration probability shape')
    k = p.shape[1]
    if len(y) != len(p) or set(y) != set(range(k)) or regularization < 0:
        raise ValueError('All classes are required in the calibration split')
    apply_calibration(p, {'temperature':1., 'class_bias':[0.]*k})
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if (weights.shape != (len(y),) or not np.isfinite(weights).all()
            or (weights <= 0).any() or not np.isfinite(regularization)):
        raise ValueError('Calibration weights must be finite and positive')
    weights = weights/weights.sum()
    logp = np.log(np.clip(p, 1e-12, 1))
    def loss(theta):
        inverse_temperature = np.exp(-theta[0])
        bias = np.r_[theta[1:], 0.]
        logits = logp*inverse_temperature+bias
        q = softmax(logits, axis=1)
        nll = np.dot(weights, logsumexp(logits, axis=1)-logits[np.arange(len(y)), y])
        residual = q.copy()
        residual[np.arange(len(y)), y] -= 1
        residual *= weights[:, None]
        gradient = np.r_[np.sum(residual*(-logp*inverse_temperature)), residual.sum(axis=0)[:-1]]
        return float(nll+regularization*np.dot(theta, theta)), gradient+2*regularization*theta
    fit = minimize(loss, np.zeros(k), jac=True, method='L-BFGS-B',
                   bounds=[(np.log(.25),np.log(4.))]+[(-4.,4.)]*(k-1))
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError('Calibration failed: ' + str(fit.message))
    return {'method':'temperature_class_bias_v1', 'temperature':float(np.exp(fit.x[0])),
            'class_bias':np.r_[fit.x[1:],0.].tolist(), 'regularization':regularization,
            'calibration_rows':len(y), 'sample_weight_used':sample_weight is not None}


def choose_positive_alert(y, probability, minimum_precision=.5):
    """Choose on tune data only; unsupported alerts remain unsupported."""
    y, p = np.asarray(y, dtype=int), np.asarray(probability, dtype=float)
    if (y.shape != p.shape or y.ndim != 1 or not 0 < minimum_precision <= 1
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()):
        raise ValueError('Invalid alert threshold inputs')
    if set(y) != {0, 1}:
        return {'status':'insufficient_evidence','reason':'Both alert classes required'}
    candidates = []
    for threshold in np.linspace(.05,.95,19):
        precision, recall, f1, _ = precision_recall_fscore_support(y,p >= threshold,labels=[1],zero_division=0)
        if precision[0] >= minimum_precision:
            candidates.append((float(f1[0]),float(precision[0]),float(threshold)))
    if not candidates:
        return {'status':'unsupported_precision_constraint','minimum_precision':minimum_precision}
    _,_,threshold = max(candidates)
    return {'status':'selected_on_tune_only','threshold':threshold,'minimum_precision':minimum_precision}


def alert_metrics(y, probability, threshold):
    precision, recall, f1, support = precision_recall_fscore_support(
        np.asarray(y,dtype=int), np.asarray(probability)>=threshold, labels=[1],zero_division=0)
    return {'precision':float(precision[0]),'recall':float(recall[0]),'f1':float(f1[0]),
            'positive_rows':int(support[0])}
