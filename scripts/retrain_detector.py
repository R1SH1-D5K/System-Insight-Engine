from database.db_manager import DatabaseManager
from analysis.context_model import ContextManager
from analysis.anomaly_detector import AnomalyDetector

DB = DatabaseManager()
rows = DB.get_all_metrics()
print('Rows:', len(rows))
cm = None
try:
    cm = ContextManager()
    print('ContextManager loaded')
except Exception as e:
    print('ContextManager load error', e)

ad = AnomalyDetector(context_manager=cm)
print('Training detector...')
ad.train(rows)
print('Trained')
