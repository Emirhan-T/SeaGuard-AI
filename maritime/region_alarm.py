"""Aynı nesne ID'si yerine bölgede kesintisiz engel kanıtını doğrular."""
import math


class RegionAlarm:
    def __init__(self,dwell_seconds=0.5,min_observations=3):
        if not math.isfinite(dwell_seconds) or dwell_seconds<0 or not isinstance(min_observations,int) or min_observations<2:
            raise ValueError('Geçersiz bölge uyarı süresi/gözlem sayısı.')
        self.dwell,self.minimum=dwell_seconds,min_observations
        self.started=None;self.observations=0;self.active=None;self.events=[]
        self.last_frame=-1;self.last_time=-1.

    def update(self,frame_index,timestamp,present):
        if frame_index!=self.last_frame+1 or not math.isfinite(timestamp) or timestamp<0 or timestamp<=self.last_time:
            raise ValueError('Kare ve video zamanı sırayla artmalı.')
        self.last_frame,self.last_time=frame_index,timestamp
        if not present:
            self.close(timestamp,'obstruction_not_observed')
            return 'clear'
        if self.started is None:
            self.started=timestamp
        self.observations+=1
        if self.active is None and timestamp-self.started+1e-9>=self.dwell and self.observations>=self.minimum:
            self.active={'event_id':len(self.events)+1,'entered_s':self.started,'confirmed_s':timestamp,
                         'confirmed_frame':frame_index,'ended_s':None,'end_reason':None}
            self.events.append(self.active)
        return 'alert' if self.active else 'pending'

    def close(self,timestamp,reason='end_of_video'):
        if self.active is not None:
            self.active.update(ended_s=timestamp,end_reason=reason)
        self.started=None;self.observations=0;self.active=None
