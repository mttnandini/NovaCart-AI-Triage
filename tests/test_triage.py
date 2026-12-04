from triage import weak_label,analyze

def test_late():assert weak_label('My order is three days late')=='Late Delivery'
def test_refund():assert weak_label('Refund still not showing')=='Refund / Return'
def test_missing():assert weak_label('My package is lost')=='Missing Package'
def test_urgent():assert analyze('My package is three days late')['priority']=='High'
def test_empty():
 try:analyze('');assert False
 except ValueError:pass
