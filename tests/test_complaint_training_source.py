from pathlib import Path
import pandas as pd
from judex.classifiers import CLASSIFIERS, TopicClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'


def test_complaint_training_is_not_the_heldout_test():
    train = pd.read_csv(DATA / 'complaint_training.csv')
    test = pd.read_csv(DATA / 'complaint_test.csv')
    assert set(train['complaint']).isdisjoint(set(test['complaint']))


def test_classifier_can_train_from_only_training_csv():
    clf = TopicClassifier(training_data_path=str(DATA / 'complaint_training.csv'))
    assert set(clf.model.classes_) == set(train_labels())


def train_labels():
    labels = set(pd.read_csv(DATA / 'complaint_training.csv')['category'].unique())
    # TopicClassifier adds starter examples for configured categories that the
    # CSV does not cover yet, so those labels are part of the trained model.
    labels.update(item.name for item in CLASSIFIERS if item.examples)
    return labels
