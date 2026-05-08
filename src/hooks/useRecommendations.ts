import { useState, useCallback } from "react";
import { supabase } from "@/integrations/supabase/client";
import { UserProfile } from "@/components/ProfileWizard";
import { Recommendation } from "@/components/RecommendationCard";
import { useToast } from "@/hooks/use-toast";

const ITEMS_PER_PAGE = 10;

const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000';

export function useRecommendations() {
  const [recommendations, setRecommendations] = useState<Recommendation[]>([]);
  const [allRecommendations, setAllRecommendations] = useState<Recommendation[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [currentPage, setCurrentPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [isSearchMode, setIsSearchMode] = useState(false);
  const { toast } = useToast();

  const paginateResults = useCallback((allRecs: Recommendation[], page: number) => {
    const startIndex = (page - 1) * ITEMS_PER_PAGE;
    const endIndex = startIndex + ITEMS_PER_PAGE;
    setRecommendations(allRecs.slice(startIndex, endIndex));
    setCurrentPage(page);
    setTotalPages(Math.ceil(allRecs.length / ITEMS_PER_PAGE));
  }, []);

  const goToPage = useCallback((page: number) => {
    paginateResults(allRecommendations, page);
  }, [allRecommendations, paginateResults]);

  const generateRecommendations = useCallback(async (
    userProfile: UserProfile,
    category: "books" | "movies" | "music"
  ) => {
    setIsLoading(true);
    setError(null);
    setRecommendations([]);
    setAllRecommendations([]);
    setIsSearchMode(false);

    try {
      const response = await fetch(`${BACKEND_URL}/api/recommend`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          origin_country: userProfile.country || 'India',
          preferred_languages: ['English'],
          style_preferences: category === 'movies' ? userProfile.movieStyle : category === 'music' ? userProfile.musicType : userProfile.bookGenre,
          personality_traits: userProfile.personalityTraits || [],
          current_mood: userProfile.mood || [],
          current_activity: userProfile.activity?.[0] || '',
          diaspora_tags: userProfile.alignments || [],
          content_type: category,
          count: 20,
        }),
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(errorText || `HTTP ${response.status}`);
      }

      const data = await response.json();

      if (data.error) {
        throw new Error(data.error);
      }

      if (data.recommendations && Array.isArray(data.recommendations)) {
        const mappedRecommendations: Recommendation[] = data.recommendations.map((rec: any) => ({
          id: rec.id || crypto.randomUUID(),
          title: rec.title,
          creator: rec.creator,
          origin: rec.year || rec.country || '',
          reason: rec.explanation || '',
          tags: rec.cultural_tags || rec.match_reasons || [],
          score: Math.round((rec.final_score || 0.5) * 100),
          platforms: rec.platform_links ? Object.entries(rec.platform_links).map(([name, url]) => ({
            name: name.replace('_', ' '),
            url: url as string,
          })) : [],
          isRegional: rec.is_regional || rec.isRegional || false,
          thumbnail: rec.cover_image_url || undefined,
        }));
        setAllRecommendations(mappedRecommendations);
        paginateResults(mappedRecommendations, 1);
      } else {
        throw new Error('Invalid response format');
      }
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to generate recommendations';
      setError(errorMessage);
      toast({
        title: "Error",
        description: errorMessage,
        variant: "destructive",
      });
      console.error("Recommendation error:", err);
    } finally {
      setIsLoading(false);
    }
  }, [toast, paginateResults]);

  const searchContent = useCallback(async (
    searchQuery: string,
    userProfile: UserProfile,
    category: "books" | "movies" | "music"
  ) => {
    setIsLoading(true);
    setError(null);
    setRecommendations([]);
    setAllRecommendations([]);
    setIsSearchMode(true);

    try {
      const response = await fetch(`${BACKEND_URL}/api/recommend`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          origin_country: userProfile.country || 'India',
          preferred_languages: ['English'],
          style_preferences: category === 'movies' ? userProfile.movieStyle : category === 'music' ? userProfile.musicType : userProfile.bookGenre,
          personality_traits: userProfile.personalityTraits || [],
          current_mood: userProfile.mood || [],
          current_activity: userProfile.activity?.[0] || '',
          diaspora_tags: userProfile.alignments || [],
          content_type: category,
          search_query: searchQuery,
          count: 20,
        }),
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(errorText || `HTTP ${response.status}`);
      }

      const data = await response.json();

      if (data.error) {
        throw new Error(data.error);
      }

      if (data.recommendations && Array.isArray(data.recommendations)) {
        const mappedRecommendations: Recommendation[] = data.recommendations.map((rec: any) => ({
          id: rec.id || crypto.randomUUID(),
          title: rec.title,
          creator: rec.creator,
          origin: rec.year || rec.country || '',
          reason: rec.explanation || '',
          tags: rec.cultural_tags || rec.match_reasons || [],
          score: Math.round((rec.final_score || 0.5) * 100),
          platforms: rec.platform_links ? Object.entries(rec.platform_links).map(([name, url]) => ({
            name: name.replace('_', ' '),
            url: url as string,
          })) : [],
          isRegional: rec.is_regional || rec.isRegional || false,
          thumbnail: rec.cover_image_url || undefined,
        }));
        setAllRecommendations(mappedRecommendations);
        paginateResults(mappedRecommendations, 1);
      } else {
        throw new Error('Invalid response format');
      }
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to search content';
      setError(errorMessage);
      toast({
        title: "Error",
        description: errorMessage,
        variant: "destructive",
      });
      console.error("Search error:", err);
    } finally {
      setIsLoading(false);
    }
  }, [toast, paginateResults]);

  const replaceRecommendation = useCallback(async (
    id: string,
    userProfile: UserProfile,
    category: "books" | "movies" | "music"
  ) => {
    await generateRecommendations(userProfile, category);
  }, [generateRecommendations]);

  return {
    recommendations,
    allRecommendations,
    isLoading,
    error,
    currentPage,
    totalPages,
    isSearchMode,
    generateRecommendations,
    searchContent,
    replaceRecommendation,
    goToPage,
  };
}
