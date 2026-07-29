'use client';

import React, { useState, useEffect, useCallback } from 'react';
import { Award, RefreshCw, ChevronDown, Clock } from 'lucide-react';
import Image from 'next/image';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'https://bhakundo-backend.onrender.com';
const ADMIN_USERNAME = 'bishaladmin';
const ADMIN_PASSWORD = 'plbishal3268';

const getApiHeaders = () => ({
  'Content-Type': 'application/json',
  'Authorization': 'Basic ' + btoa(`${ADMIN_USERNAME}:${ADMIN_PASSWORD}`)
});

const CURRENT_SEASON = '2026-27';

const getTeamLogo = (teamName) => {
  const filename = teamName.replace(/\s+/g, '_').replace('&', 'and') + '.png';
  return `/team-logos/${filename}`;
};

const getFormColor = (result) => {
  if (result === 'W') return 'bg-green-500';
  if (result === 'D') return 'bg-yellow-500';
  return 'bg-red-500';
};

export default function Standings({ darkMode }) {
  const [standings, setStandings]           = useState([]);
  const [loading, setLoading]               = useState(true);
  const [lastUpdated, setLastUpdated]       = useState('');
  const [isMounted, setIsMounted]           = useState(false);
  const [selectedSeason, setSelectedSeason] = useState(CURRENT_SEASON);
  const [availableSeasons, setAvailableSeasons] = useState([]);
  const [seasonsLoading, setSeasonsLoading] = useState(false);
  const [selectorOpen, setSelectorOpen]     = useState(false);

  const cardBg      = darkMode ? 'bg-slate-800/90 backdrop-blur-lg border-slate-700' : 'bg-white/90 backdrop-blur-lg border-blue-100';
  const textPrimary = darkMode ? 'text-white' : 'text-slate-900';
  const textSecondary = darkMode ? 'text-slate-300' : 'text-slate-600';
  const dropdownBg  = darkMode ? 'bg-slate-700 border-slate-600' : 'bg-white border-blue-100';

  // ------------------------------------------------------------------
  // Fetch available historical seasons once on mount
  // ------------------------------------------------------------------
  const loadAvailableSeasons = useCallback(async () => {
    setSeasonsLoading(true);
    try {
      const res = await fetch(`${API_BASE_URL}/standings/seasons`, { headers: getApiHeaders() });
      if (res.ok) {
        const data = await res.json();
        setAvailableSeasons(data.seasons || []);
      }
    } catch (err) {
      console.error('Failed to load available seasons:', err);
    } finally {
      setSeasonsLoading(false);
    }
  }, []);

  // ------------------------------------------------------------------
  // Fetch standings for selected season
  // ------------------------------------------------------------------
  const fetchStandings = useCallback(async (season = selectedSeason) => {
    setLoading(true);
    try {
      if (season === CURRENT_SEASON) {
        // Live / current season
        const res  = await fetch(`${API_BASE_URL}/standings`, { headers: getApiHeaders() });
        const data = await res.json();
        setStandings(data.standings || []);
        setLastUpdated(data.last_updated ? new Date(data.last_updated).toLocaleString() : '');
      } else {
        // Historical season
        const res  = await fetch(`${API_BASE_URL}/standings/history?season=${encodeURIComponent(season)}`, { headers: getApiHeaders() });
        const data = await res.json();
        setStandings(data.standings || []);
        setLastUpdated(data.last_updated ? new Date(data.last_updated).toLocaleString() : '');
      }
    } catch (err) {
      console.error('Failed to load standings:', err);
    } finally {
      setLoading(false);
    }
  }, [selectedSeason]);

  // On mount: load season list + current standings, start auto-refresh
  useEffect(() => {
    setIsMounted(true);
    loadAvailableSeasons();
    fetchStandings(CURRENT_SEASON);

    const interval = setInterval(() => {
      if (selectedSeason === CURRENT_SEASON) fetchStandings(CURRENT_SEASON);
    }, 60000);
    return () => clearInterval(interval);
  }, []);                                       // eslint-disable-line react-hooks/exhaustive-deps

  // Re-fetch when season changes
  useEffect(() => {
    if (isMounted) fetchStandings(selectedSeason);
  }, [selectedSeason]);                         // eslint-disable-line react-hooks/exhaustive-deps

  const handleSeasonSelect = (season) => {
    setSelectedSeason(season);
    setSelectorOpen(false);
  };

  const isCurrentSeason = selectedSeason === CURRENT_SEASON;

  // Build full season dropdown list: current season first, then DB history newest→oldest
  const allSeasonOptions = [
    { season: CURRENT_SEASON, label: `${CURRENT_SEASON} (Current)`, isCurrent: true },
    ...availableSeasons.map((s) => ({ season: s.season, label: s.season, isCurrent: false })),
  ];

  return (
    <div className="px-4 sm:px-6 md:px-8 lg:px-12 py-6 md:py-12 overflow-x-hidden">
      <div className="max-w-7xl mx-auto">
        <div className={`${cardBg} border rounded-xl md:rounded-2xl p-4 sm:p-6 shadow-xl`}>

          {/* ── Header row ── */}
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between mb-4 sm:mb-6 gap-3">
            <h2 className={`text-xl sm:text-2xl md:text-3xl font-bold ${textPrimary} flex items-center space-x-2 sm:space-x-3`}>
              <Award className="text-yellow-500 w-6 h-6 sm:w-7 sm:h-7 md:w-8 md:h-8 flex-shrink-0" />
              <span>Premier League</span>
              <span className="text-blue-500">{selectedSeason}</span>
            </h2>

            <div className="flex items-center gap-2 flex-shrink-0">
              {/* Season selector */}
              <div className="relative">
                <button
                  onClick={() => setSelectorOpen((v) => !v)}
                  className={`flex items-center gap-2 px-3 py-2 rounded-lg border text-sm font-medium transition-all
                    ${darkMode
                      ? 'bg-slate-700 border-slate-600 text-white hover:border-blue-400'
                      : 'bg-white border-blue-200 text-slate-700 hover:border-blue-400'}`}
                >
                  <Clock size={14} />
                  <span>{selectedSeason}</span>
                  <ChevronDown size={14} className={`transition-transform ${selectorOpen ? 'rotate-180' : ''}`} />
                </button>

                {selectorOpen && (
                  <div className={`absolute right-0 mt-1 w-44 rounded-lg border shadow-xl z-50 overflow-hidden ${dropdownBg}`}>
                    {seasonsLoading ? (
                      <div className={`px-4 py-3 text-sm ${textSecondary}`}>Loading seasons…</div>
                    ) : (
                      <div className="max-h-64 overflow-y-auto">
                        {allSeasonOptions.map((opt) => (
                          <button
                            key={opt.season}
                            onClick={() => handleSeasonSelect(opt.season)}
                            className={`w-full text-left px-4 py-2 text-sm transition-colors
                              ${selectedSeason === opt.season
                                ? 'bg-blue-500 text-white'
                                : darkMode
                                  ? 'text-slate-200 hover:bg-slate-600'
                                  : 'text-slate-700 hover:bg-blue-50'}`}
                          >
                            {opt.label}
                          </button>
                        ))}
                        {allSeasonOptions.length === 1 && (
                          <div className={`px-4 py-2 text-xs ${textSecondary} italic`}>
                            Historical data not yet loaded
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Refresh button (only for current season) */}
              {isCurrentSeason && (
                <button
                  onClick={() => fetchStandings(CURRENT_SEASON)}
                  disabled={loading}
                  className="flex items-center gap-2 px-3 sm:px-4 py-2 bg-gradient-to-r from-blue-500 to-cyan-500 text-white rounded-lg hover:shadow-lg transition-all disabled:opacity-50 text-sm"
                >
                  <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
                  <span>Refresh</span>
                </button>
              )}
            </div>
          </div>

          {/* ── Last updated row ── */}
          {isMounted && lastUpdated && (
            <div className={`text-xs sm:text-sm ${textSecondary} mb-3 sm:mb-4 flex flex-col sm:flex-row items-start sm:items-center space-y-1 sm:space-y-0 sm:space-x-2`}>
              <div className="flex items-center space-x-2">
                {isCurrentSeason && <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse" />}
                <span>
                  {isCurrentSeason ? 'Last updated: ' : 'Data fetched: '}
                  {lastUpdated}
                </span>
              </div>
              {isCurrentSeason && <span className="text-xs opacity-70">(Auto-refreshes every 60s)</span>}
              {!isCurrentSeason && <span className="text-xs opacity-70 italic">Final standings</span>}
            </div>
          )}

          {/* ── Loading skeleton ── */}
          {loading && (
            <div className="space-y-2 py-4">
              {[...Array(20)].map((_, i) => (
                <div key={i} className={`h-10 rounded-lg animate-pulse ${darkMode ? 'bg-slate-700' : 'bg-slate-100'}`} />
              ))}
            </div>
          )}

          {/* ── Table ── */}
          {!loading && standings.length > 0 && (
            <div className="overflow-x-auto -mx-2 sm:mx-0">
              <div className="inline-block min-w-full align-middle">
                <table className="min-w-full">
                  <thead>
                    <tr className={`border-b ${darkMode ? 'border-gray-700' : 'border-gray-200'}`}>
                      <th className={`text-left py-2 sm:py-3 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm font-bold sticky left-0 ${cardBg} z-10`}>#</th>
                      <th className={`text-left py-2 sm:py-3 px-2 sm:px-4 ${textSecondary} text-xs sm:text-sm font-bold sticky left-6 sm:left-8 ${cardBg} z-10 min-w-[140px] sm:min-w-[180px]`}>Team</th>
                      <th className={`text-center py-2 sm:py-3 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm font-bold`}>P</th>
                      <th className={`text-center py-2 sm:py-3 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm font-bold`}>W</th>
                      <th className={`text-center py-2 sm:py-3 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm font-bold`}>D</th>
                      <th className={`text-center py-2 sm:py-3 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm font-bold`}>L</th>
                      <th className={`text-center py-2 sm:py-3 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm font-bold`}>GF</th>
                      <th className={`text-center py-2 sm:py-3 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm font-bold`}>GA</th>
                      <th className={`text-center py-2 sm:py-3 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm font-bold`}>GD</th>
                      <th className={`text-center py-2 sm:py-3 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm font-bold`}>Pts</th>
                      {isCurrentSeason && (
                        <th className={`text-left py-2 sm:py-3 px-2 sm:px-4 ${textSecondary} text-xs sm:text-sm font-bold min-w-[120px]`}>Form</th>
                      )}
                    </tr>
                  </thead>
                  <tbody>
                    {standings.map((team, idx) => (
                      <tr
                        key={idx}
                        className={`border-b ${darkMode ? 'border-gray-700/50' : 'border-gray-200'} hover:bg-blue-500/5 transition-colors ${
                          team.position <= 4  ? 'bg-blue-500/10'   :
                          team.position === 5 ? 'bg-orange-500/10' :
                          team.position >= 18 ? 'bg-red-500/10'    : ''
                        }`}
                      >
                        <td className={`py-2 sm:py-4 px-1 sm:px-2 font-bold ${textPrimary} text-sm sm:text-base md:text-lg sticky left-0 ${cardBg} z-10`}>
                          {team.position}
                        </td>
                        <td className={`py-2 sm:py-4 px-2 sm:px-4 sticky left-6 sm:left-8 ${cardBg} z-10`}>
                          <div className="flex items-center space-x-2 sm:space-x-3">
                            <Image
                              src={getTeamLogo(team.team)}
                              alt={team.team}
                              width={32}
                              height={32}
                              unoptimized
                              className="rounded w-6 h-6 sm:w-8 sm:h-8 flex-shrink-0"
                              onError={(e) => { e.target.style.display = 'none'; }}
                            />
                            <span className={`${textPrimary} font-medium text-xs sm:text-sm md:text-base truncate max-w-[100px] sm:max-w-none`}>
                              {team.team}
                            </span>
                          </div>
                        </td>
                        <td className={`text-center py-2 sm:py-4 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm`}>{team.played}</td>
                        <td className={`text-center py-2 sm:py-4 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm`}>{team.won}</td>
                        <td className={`text-center py-2 sm:py-4 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm`}>{team.drawn}</td>
                        <td className={`text-center py-2 sm:py-4 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm`}>{team.lost}</td>
                        <td className={`text-center py-2 sm:py-4 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm`}>{team.goals_for ?? team.gf}</td>
                        <td className={`text-center py-2 sm:py-4 px-1 sm:px-2 ${textSecondary} text-xs sm:text-sm`}>{team.goals_against ?? team.ga}</td>
                        <td className={`text-center py-2 sm:py-4 px-1 sm:px-2 ${textSecondary} font-medium text-xs sm:text-sm`}>
                          {(team.goal_difference ?? team.gd) > 0 ? '+' : ''}{team.goal_difference ?? team.gd}
                        </td>
                        <td className={`text-center py-2 sm:py-4 px-1 sm:px-2 font-bold ${textPrimary} text-sm sm:text-base md:text-lg`}>{team.points}</td>
                        {isCurrentSeason && (
                          <td className="py-2 sm:py-4 px-2 sm:px-4">
                            <div className="flex space-x-1">
                              {Array.isArray(team.form) && team.form.map((result, i) => (
                                <div key={i} className={`w-5 h-5 sm:w-6 sm:h-6 ${getFormColor(result)} rounded flex items-center justify-center text-white text-xs font-bold shadow-sm`}>
                                  {result}
                                </div>
                              ))}
                            </div>
                          </td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* ── Empty state ── */}
          {!loading && standings.length === 0 && (
            <div className={`text-center py-12 ${textSecondary}`}>
              <Award className="mx-auto mb-3 opacity-30 w-12 h-12" />
              <p className="font-medium">No standings available for {selectedSeason}</p>
              {!isCurrentSeason && (
                <p className="text-xs mt-1 opacity-70">Historical data may not have been fetched yet.</p>
              )}
            </div>
          )}

          {/* ── Legend ── */}
          <div className="mt-4 sm:mt-6 flex flex-wrap items-center justify-center gap-4 sm:gap-6 text-xs sm:text-sm">
            <div className="flex items-center space-x-2">
              <div className="w-3 h-3 sm:w-4 sm:h-4 bg-blue-500 rounded flex-shrink-0" />
              <span className={textSecondary}>Champions League (1–4)</span>
            </div>
            <div className="flex items-center space-x-2">
              <div className="w-3 h-3 sm:w-4 sm:h-4 bg-orange-500 rounded flex-shrink-0" />
              <span className={textSecondary}>Europa League (5)</span>
            </div>
            <div className="flex items-center space-x-2">
              <div className="w-3 h-3 sm:w-4 sm:h-4 bg-red-500 rounded flex-shrink-0" />
              <span className={textSecondary}>Relegation (18–20)</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
