import unittest
from maritime.alerts import AlertEngine, Detection, contains, validate_polygon

ZONE = [[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]]


def detection(track_id=1,label='swimmer',inside=True):
    return Detection(track_id,label,0.8,(40,30,60,60) if inside else (0,0,10,10))


class AlertTests(unittest.TestCase):
    def test_polygon_boundary_is_inside(self):
        self.assertTrue(contains((0.2,0.3),ZONE))
        self.assertTrue(contains((0.5,0.5),ZONE))
        self.assertFalse(contains((0.1,0.5),ZONE))

    def test_invalid_zone_rejected(self):
        for points in ([],[[0,0],[1,1],[0,1],[1,0]],[[0,0],[1,0],[float('nan'),1]],
                       [[0,0],[1,0],[1,0],[0,1]],[[0,0],[1,0],[0.5,0.2],[1,1],[0,1]]):
            with self.subTest(points=points),self.assertRaises(ValueError):
                validate_polygon(points)

    def test_alert_requires_duration_and_observations(self):
        engine = AlertEngine(ZONE,0.5,3)
        self.assertEqual(engine.update(0,0,[detection()],100,100)[1]['state'],'pending')
        self.assertEqual(engine.update(1,0.5,[detection()],100,100)[1]['state'],'pending')
        self.assertEqual(engine.update(2,0.6,[detection()],100,100)[1]['state'],'alert')
        engine.update(3,0.7,[detection()],100,100)
        self.assertEqual(len(engine.events),1)
        self.assertEqual(engine.events[0]['confirmed_s'],0.6)

    def test_missing_frame_resets_dwell(self):
        engine = AlertEngine(ZONE,0.5,2)
        engine.update(0,0,[detection()],100,100)
        engine.update(1,0.4,[],100,100)
        state = engine.update(2,0.6,[detection()],100,100)
        self.assertEqual(state[1]['state'],'pending')
        self.assertEqual(len(engine.events),0)
        self.assertEqual(engine.update(3,1.1,[detection()],100,100)[1]['state'],'alert')

    def test_missing_track_closes_confirmed_event(self):
        engine = AlertEngine(ZONE,0,2)
        engine.update(0,0,[detection()],100,100)
        engine.update(1,0.1,[detection()],100,100)
        engine.update(2,0.2,[],100,100)
        self.assertEqual(engine.events[0]['end_reason'],'not_observed')
        self.assertEqual(engine.events[0]['last_seen_s'],0.1)

    def test_leave_reenter_produces_separate_events(self):
        engine = AlertEngine(ZONE,0,2)
        for i,inside in enumerate([True,True,False,True,True]):
            engine.update(i,i/10,[detection(inside=inside)],100,100)
        engine.close(0.5)
        self.assertEqual(len(engine.events),2)
        self.assertEqual([e['end_reason'] for e in engine.events],['left_zone','end_of_video'])

    def test_class_change_resets_confirmation(self):
        engine = AlertEngine(ZONE,0,2)
        engine.update(0,0,[detection()],100,100)
        engine.update(1,0.1,[detection()],100,100)
        state = engine.update(2,0.2,[detection(label='boat_ship')],100,100)
        self.assertEqual(state[1]['state'],'pending')
        self.assertEqual(engine.events[0]['end_reason'],'class_changed')

    def test_independent_tracks(self):
        engine = AlertEngine(ZONE,0,2)
        engine.update(0,0,[detection(1)],100,100)
        states = engine.update(1,0.1,[detection(1),detection(2)],100,100)
        self.assertEqual(states[1]['state'],'alert')
        self.assertEqual(states[2]['state'],'pending')

    def test_low_confidence_resets_dwell(self):
        engine = AlertEngine(ZONE,0.5,2,min_confidence=0.25)
        engine.update(0,0,[detection()],100,100)
        low = Detection(1,'swimmer',0.15,(40,30,60,60))
        self.assertEqual(engine.update(1,0.4,[low],100,100)[1]['state'],'low_confidence')
        self.assertEqual(engine.update(2,0.6,[detection()],100,100)[1]['state'],'pending')
        self.assertEqual(len(engine.events),0)

    def test_reordered_or_skipped_frames_rejected(self):
        for frame,t in ((0,0),(2,0.1),(1,0),(1,float('inf'))):
            with self.subTest(frame=frame,t=t),self.assertRaises(ValueError):
                engine = AlertEngine(ZONE)
                engine.update(0,0,[],100,100)
                engine.update(frame,t,[],100,100)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            AlertEngine(ZONE).update(0,0,[detection(),detection()],100,100)

    def test_dwell_uses_source_time(self):
        # Farklı kaynak FPS'lerinde onay, en erken yarım saniyede olmalı.
        for fps in (10,30,60):
            engine = AlertEngine(ZONE,0.5,3)
            for i in range(fps+1):
                engine.update(i,i/fps,[detection()],100,100)
            self.assertEqual(engine.events[0]['confirmed_s'],0.5)


if __name__ == '__main__':
    unittest.main()
