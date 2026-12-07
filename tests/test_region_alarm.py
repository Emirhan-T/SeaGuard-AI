import unittest
from maritime.region_alarm import RegionAlarm


class RegionAlarmTests(unittest.TestCase):
    def test_region_requires_time_and_multiple_frames(self):
        alarm=RegionAlarm(0.5,3)
        self.assertEqual(alarm.update(0,0,True),'pending')
        self.assertEqual(alarm.update(1,0.5,True),'pending')
        self.assertEqual(alarm.update(2,0.6,True),'alert')
        self.assertEqual(len(alarm.events),1)
        self.assertEqual(alarm.update(3,0.7,True),'alert')
        self.assertEqual(len(alarm.events),1)
        self.assertEqual(alarm.update(4,0.8,False),'clear')
        self.assertEqual(alarm.events[0]['ended_s'],0.8)

    def test_break_resets_duration(self):
        alarm=RegionAlarm(0.5,2)
        alarm.update(0,0,True)
        alarm.update(1,0.4,False)
        self.assertEqual(alarm.update(2,0.6,True),'pending')
        self.assertEqual(alarm.update(3,1.1,True),'alert')
        self.assertEqual(alarm.events[0]['entered_s'],0.6)

    def test_end_and_reentry_create_separate_events(self):
        alarm=RegionAlarm(0,2)
        for i,present in enumerate((True,True,False,True,True)):
            alarm.update(i,i/10,present)
        alarm.close(0.5)
        self.assertEqual(len(alarm.events),2)
        self.assertEqual(alarm.events[-1]['end_reason'],'end_of_video')

    def test_reordered_time_or_skipped_frame_rejected(self):
        for frame,t in ((0,0),(1,0),(2,0.2),(1,float('nan'))):
            alarm=RegionAlarm()
            alarm.update(0,0,False)
            with self.assertRaises(ValueError):
                alarm.update(frame,t,True)


if __name__=='__main__':
    unittest.main()
