"""Yarışma/sürüm bağlamını rover başlangıç analizi kapsamıyla karşılaştırır."""

from dataclasses import asdict,dataclass

ERC_RULES = 'https://drive.google.com/file/d/1eMiUwws_7kugarypcZ06cwV4LhNhMauv/view'
URC_2026 = 'https://urc.marssociety.org/home/about-urc/history/urc2026/urc2026-qa'
URC_2027 = 'https://urc.marssociety.org/home/requirements-guidelines/qa'


@dataclass(frozen=True)
class CompetitionContext:
    competition: str = 'research'
    task: str = 'offline_analysis'
    imagery_source: str = 'offline_dataset'
    start_selection_authorized: bool = False
    authorization_source: str = ''

    def __post_init__(self):
        if self.competition not in ('research','erc_2026','urc_2026','urc_2027'):
            raise ValueError('Desteklenmeyen yarışma bağlamı; research veya açık yarışma sürümü kullanın.')
        if self.imagery_source not in ('offline_dataset','organizer_provided','live_drone'):
            raise ValueError('Görüntü kaynağı offline_dataset, organizer_provided veya live_drone olmalı.')
        if type(self.start_selection_authorized) is not bool or not isinstance(self.authorization_source,str):
            raise ValueError('Başlangıç seçimi yetki beyanı geçersiz.')
        if self.start_selection_authorized and not self.authorization_source.strip():
            raise ValueError('Serbest başlangıç seçimi için organizatörün yetki kaynağı belirtilmeli.')


def assess_context(context, mission):
    sources = {'erc_2026':ERC_RULES,'urc_2026':URC_2026,'urc_2027':URC_2027}
    if context.competition == 'research':
        return {**asdict(context),'status':'research_only','competition_approval':False}
    tasks = {'erc_2026':('traverse','droning'), 'urc_2026':('delivery','autonomy'),
             'urc_2027':('delivery','autonomy')}
    if context.task not in tasks[context.competition]:
        raise ValueError('Bu yarışma sürümü için desteklenmeyen görev adı.')
    if context.competition == 'erc_2026' and context.task == 'droning':
        raise ValueError('ERC 2026 Rev.3 Droning, drone hassas iniş görevidir; rover başlangıç alanı akışı bu görevi gerçekleştirmez.')
    if context.imagery_source == 'live_drone':
        if context.competition == 'erc_2026':
            raise ValueError('ERC 2026 Rev.3 drone kullanımını Droning alt göreviyle sınırlar; Traverse için canlı drone bağlamı kabul edilmedi.')
        if context.competition == 'urc_2026' and context.task != 'delivery':
            raise ValueError('URC 2026 Q&A drone kullanımını Delivery göreviyle sınırlar.')
    if mission.mode == 'select_within_zone' and not context.start_selection_authorized:
        raise ValueError('Yarışmada serbest başlangıç seçimi varsayılmaz; sabit başlangıcı değerlendirin veya açık yetki kaynağı belirtin.')
    return {**asdict(context),'status':'rule_screening_passed','competition_approval':False,
            'source':sources[context.competition],
            'interpretation':'Versioned scope check only. Authorization is user-declared; no flight permission, control or physical safety certification.'}
