"""Transparent weak-supervision baseline; no human-validated ground truth."""
import re
from functools import lru_cache

PATTERNS = {
 'Late Delivery': [r'late',r'behind schedule',r'delayed',r'hasn.t arrived',r'still hasn.t arrived',r'past (the )?(estimated|promised|delivery) date',r'shipping was slow',r'well after',r'never arrived',r'not arrived',r'waiting for (my|the) (order|package)',r'longer than expected'],
 'Missing Package': [r'missing package',r'package (is )?lost',r'lost (my |the )?(package|parcel|order)',r'marked delivered.*(not|never|can.t)',r'says delivered.*(not|never|can.t)',r'package was stolen',r'never received'],
 'Tracking / Updates': [r'track',r'no update',r'no notification',r'where is my order',r'where.s my order',r'status (hasn.t|isn.t)',r'no shipping info'],
 'Damaged / Wrong Item': [r'damaged',r'broken',r'cracked',r'dented',r'defective',r'wrong item',r'not what i ordered',r'wrong size',r'doesn.t match',r'stopped working',r'not working',r'dropping its connection'],
 'Refund / Return': [r'refund',r'return',r'exchange',r'chargeback',r'money back',r'return label',r'cancel my order'],
 'Billing / Promotion': [r'charged',r'charge',r'coupon',r'discount',r'promo',r'offer',r'price',r'payment',r'checkout'],
}
PRIORITY={'Missing Package':'High','Late Delivery':'Medium','Tracking / Updates':'Medium','Damaged / Wrong Item':'Medium','Refund / Return':'Medium','Billing / Promotion':'Medium','General Feedback':'Low'}
ACTIONS={
 'Late Delivery':'Check promised date and carrier status; contact the customer with an update.',
 'Missing Package':'Verify proof of delivery and open a missing-package investigation.',
 'Tracking / Updates':'Check carrier tracking and send the latest verified shipment update.',
 'Damaged / Wrong Item':'Request order details and offer a replacement or return review.',
 'Refund / Return':'Check return/refund status and route to the returns team.',
 'Billing / Promotion':'Review the transaction and promotion terms with billing support.',
 'General Feedback':'Log the feedback; route unclear issues for human review.'}

def weak_label(message):
 t=str(message).lower(); scores={k:sum(bool(re.search(p,t)) for p in pats) for k,pats in PATTERNS.items()}
 if not any(scores.values()):return 'General Feedback'
 # specific lost/delivered problem outranks general lateness; refunds outrank product issues when explicitly requested
 order=['Missing Package','Refund / Return','Damaged / Wrong Item','Late Delivery','Tracking / Updates','Billing / Promotion']
 return sorted(order,key=lambda k:(-scores[k],order.index(k)))[0]

def urgency(message,category):
 t=str(message).lower();reasons=[];level=PRIORITY.get(category,'Low')
 if re.search(r'(three|four|five|six|seven|3|4|5|6|7|multiple|several) days? (late|overdue|behind)',t):level='High';reasons.append('Several days overdue')
 if re.search(r'(again|third time|second time|multiple times|several times|repeatedly|still no response|no one (has )?responded)',t):level='High';reasons.append('Repeated contact or unresolved issue')
 if category=='Missing Package':reasons.append('Potential missing shipment')
 if re.search(r'(urgent|asap|immediately|right away)',t):level='High';reasons.append('Customer explicitly requests urgency')
 if not reasons:reasons.append('Default priority for the detected issue')
 return level,'; '.join(reasons)

@lru_cache(maxsize=1)
def load_model():
 try:
  import joblib
  from pathlib import Path
  p=Path(__file__).parent/'model.joblib'
  return joblib.load(p) if p.exists() else None
 except Exception:return None

def analyze(message):
 if not str(message).strip():raise ValueError('Please enter a customer message.')
 rule=weak_label(message);category=rule;model=load_model();confidence=None
 if model is not None:
  probs=model.predict_proba([message])[0];best=int(probs.argmax());prediction=model.classes_[best];confidence=float(probs[best]);
  # use high-precision explicit keywords when present; otherwise use model if confident
  if rule=='General Feedback' and confidence>=0.48:category=prediction
  elif rule!='General Feedback':category=rule
  else:category='Needs Human Review'
 level,reason=urgency(message,category)
 if category=='Needs Human Review':level='Medium';reason='Model uncertain; manual review recommended'
 return {'category':category,'priority':level,'reason':reason,'suggested_action':ACTIONS.get(category,'Send to a human support agent for review.'),'model_confidence':confidence,'method':'Keyword-assisted weak-label baseline; model trained on auto-generated labels (not human validated)'}
