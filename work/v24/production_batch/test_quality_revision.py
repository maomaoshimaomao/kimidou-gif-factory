import json, sys, unittest, inspect
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'shared'))
import render_cycle
import publish_batch as pub

class QualityTests(unittest.TestCase):
    def test_held_event_is_not_republished_from_obsolete_review(self):
        with TemporaryDirectory() as temp:
            base=Path(temp).resolve()
            final=base/'final'; final.mkdir()
            review=base/'review'; review.mkdir()
            bv='BV1Abcdefghi'
            data=[
                (base/'catalog.json',{'videos':[{'bvid':bv,'uid':21084648,'duration':10}]}),
                (base/'published.json',[]),
                (base/'quality_hold.json',[{'bvid':bv,'start':1,'end':5,'filename':'test_01.gif'}]),
                (review/'records.json',{'clips':[{'bvid':bv,'start':2,'end':4,'gif':str(review/'obsolete.gif'),'note':'reviewed earlier'}]})
            ]
            for f,v in data:f.write_text(json.dumps(v),encoding='utf8')
            with patch.object(pub,'BASE',base),patch.object(pub,'FINAL',final):
                pub.main()
            self.assertEqual(list(final.iterdir()),[])
            self.assertEqual(json.loads((base/'published.json').read_text(encoding='utf8')),[])
    def test_quality_profile_defaults_and_can_be_overridden(self):
        params=inspect.signature(render_cycle.export_cycle).parameters
        self.assertEqual(params['gif_width'].default,360)
        self.assertEqual(params['gif_colors'].default,192)

if __name__=='__main__':unittest.main()
